# Matched sample40 vs all-position control — c11–c20 extension protocol

Status: **frozen before any c11–c20 training work**. This record is additive to
`protocols/matched_control_design.md` (the original c1–c10 experiment) and does
not modify that design.

## Scope of the extension

- The original matched-control experiment permitted **10–20 iterations per
  arm**. The c1–c10 block completed 10/10 verified depths per arm and its
  conclusion was **overall inconclusive**: sample40 showed a favourable but
  unresolved overall book-value point estimate, a confidence-interval-resolved
  **won-class** value gain, and a borderline **lost-class** value change; the
  direct arena (0.544 / 1000 games) did not resolve a difference.
- Both arms will now complete the **fixed upper bound of 20 total iterations**
  (c11–c20) from the same shared immutable anchor lineage — no new anchor, no
  restart, no checkpoint substitution.
- **No recipe, metric, threshold, or selection-rule change** of any kind is made
  by this extension. The only difference between arms remains
  `max_positions_per_game` (40 `evenly_spaced_v1` vs 0 `all_rows`).

## Frozen recipe (identical across arms)

Architecture b8c128 (8×128, SE16, policy 32 / value 64 / moves-left 64 heads,
2,748,385 params), games 1000, reads pinned 300, `max_positions` 250,000,
epochs/batch/LR/replay/source mix/temperature as in the frozen settings, plus
every frozen evaluator input below.

## Pre-extension provenance (recorded before training)

| item | value |
|---|---|
| shared anchor sha256 | `ed1a4c6447b76338ba2dbb8aee18796858bcdc6b3e0e4a60d00f95d16ba4398b` |
| control c10 output (iter246) sha256 | `a20b9c9b89482c1872159be667e682d0d0182a7b9b25a06e9f975d3834fb2ee6` |
| sample40 c10 output (iter246) sha256 | `e80d35567f0016e3a0d9fc266683b6b02ae61d74f9cce0ef006ef85d6940ae97` |
| settings sha256 | `ec10c8acc55b921dcf338b82ddcc955eb171615271279de547e3e2672442afbf` |
| frozen search suite sha256 | `c2aff2943620be4e4f9f1e66b881da61f1e8453944b34c4b47b7c85d751a6a2d` |
| book corpus sha256 | `b83d1366560fe71c45ba4fc027520b6dcbbf2070648905b3e3532c5b3909f7c2` |
| git sha at protocol freeze | `04f692c327598c5f37ee9bec44333427fca3ec2c` |
| provenance schema | `replay_provenance_v1` (version 1) |
| sampling ledger schema | `sampling_ledger_v1` |
| gradient audit schema | `gradient_audit_v1` |

## Observability added before training (Phase B)

- **Replay provenance** (`beta_chess/replay_provenance.py`, default on):
  group-level observed insertion/selection iterations, generator hash where the
  arm's own lifecycle corroborates it, current/replay/external classification,
  effective keep ratio, and rows entering/retained by the replay cap. Written
  atomically to `datasets/iter<N>/_replay_provenance_sources.jsonl` and embedded
  compactly in `training_lifecycle.jsonl`. Legacy rows are
  `LEGACY_AGE_UNAVAILABLE`, never estimated. Age buckets: current, 1-2, 3-5,
  6-10, 11+.
- **Gradient audit** `BETACHESS_GRADIENT_AUDIT=1` for both arms via the isolated
  driver environment only (`gradient_audit_<arm>.jsonl` per arm); shared
  `settings.json` stays untouched (`log_activations=false`).
- **Activation probes**: the same frozen probe list/hash evaluated on both arms
  at the same checkpoint cadence (final c20 checkpoint).
- **Sampling ledger** stays buffered, per-game, atomic — no synchronous write
  per selected position.
- **Performance decomposition** (`tools/performance_decomposition.py`) is kept
  as the c1–c10 baseline and rerun over c1–c20 after the extension. It is
  descriptive telemetry only: measured bottlenecks do not justify an
  optimization, and the combined MCTS+NN figure must not be presented as proof
  that Rust search or NN inference alone is the bottleneck.

## Endpoint and analysis rules

- **Primary endpoint: the c20 checkpoint of each arm.** Intermediate c11–c19
  data are diagnostic trajectory evidence only; the best retrospectively
  observed intermediate checkpoint is never a winner.
- Full-corpus paired book bootstrap (10,000 resamples, seed 7), overall/won/lost
  class value accuracy, winning-policy top-1/top-5, frozen search-quality and
  holdout metrics, class-specific predicted-WDL/confusion/calibration, observed
  sampling-ledger comparison, replay-age/source-mix comparison (newly observed
  vs legacy-unavailable), gradient-audit comparison, activation-probe
  comparison, and the c1–c20 performance decomposition.
- Classification vocabulary: `SAMPLE40_BROADLY_FAVORABLE`,
  `SAMPLE40_CLASS_TRADEOFF`, `ALL_POSITIONS_BROADLY_FAVORABLE`,
  `ALL_POSITIONS_CLASS_TRADEOFF`, `INCONCLUSIVE`, `MIXED_EXTERNAL_EVIDENCE`,
  `OPERATIONAL_FAILURE`.
- Won and lost class conclusions are never averaged into a favourable aggregate
  narrative when they disagree.

## Required conclusion language

- No direct arena-strength claim is made; the direct arena stays diagnostic-only
  and is never a continuation, promotion, or adoption signal.
- No automatic promotion, production adoption, or checkpoint selection occurs.
- A class tradeoff is not equivalent to overall model improvement.
- A non-firing catastrophic-deterioration gate is not evidence of efficacy.
- Replay age is observed only for newly instrumented data; legacy rows remain
  explicitly unavailable where applicable.
- GradScaler-contained skipped steps are reported separately from loss or
  parameter instability.
- This is a matched 20-iteration comparison from one shared immutable anchor; it
  does not establish architecture-scale, replay-scale, or bot-data conclusions.

## Hard operational stops (only these)

Checkpoint output hash equal to input hash on a claimed-completed iteration;
broken lineage or missing required lifecycle/checkpoint evidence; missing
required book/suite/holdout/ledger/audit/performance record for a completed
depth; non-finite loss; non-finite parameters after an optimizer attempt;
gradient-audit write failure or undeterminable post-step finiteness; invalid
sparse-policy integrity; sampling/provenance schema mismatch; recipe mismatch
across arms beyond the declared sampling intervention; frozen evaluator/corpus/
holdout/probe hash change; production mutation; unrecoverable worker failure
after bounded retry; disk/resource exhaustion threatening artifacts.

Explicit non-stops: arena score, book dip, inconclusive bootstrap, won/lost
tradeoff, search/holdout regression without an integrity failure, temporary
loss-gap widening, GradScaler-contained skipped steps with finite post-step
parameters.

## Outputs and end state

Local (gitignored): per-arm evidence, diagnostics packages, extension manifest,
preflight and architecture compatibility reports, final c20 decision report.
Tracked: this protocol, the compact result summary after c20, and source/test
changes. End state: **DECISION_REVIEW_REQUIRED** — no automatic production
adoption, no further experiment launch.

## Addendum: audited rerun after the c11/c12 hard stop (2026-09-20)

The first c11–c20 attempt hard-stopped with `FAILED_MISSING_GRADIENT_AUDIT`.
The driver had only routed `BETACHESS_GRADIENT_AUDIT_OUT` when the operator's
shell already exported `BETACHESS_GRADIENT_AUDIT=1`; the omission disabled the
audit for every c11+ depth. The completed unaudited depths were **not equal
across arms** (sample40 c11 only; control c11 and c12), so the arms were no
longer equally instrumented after c10.

Corrections now frozen:

- The **driver owns audit enablement**. `run_positions_ab.py` constructs each
  child-arm environment itself with `BETACHESS_GRADIENT_AUDIT=1` and a distinct
  per-arm sink `<root>/<arm>/gradient_audit.jsonl`. An operator shell export is
  no longer required or trusted.
- A **fresh-child-subprocess preflight** validates the exact child environment
  before any worker launches (audit enabled at import, module import, sink
  parent creatable/writable, distinct paths). Failure is fail-closed:
  `FAILED_MISSING_GRADIENT_AUDIT`, no worker launched.
- An **automatic paired-depth audit gate** runs once both arms complete a
  depth (the pre-registered gate is c11): it verifies audit records, sampling
  ledgers, replay provenance, lineage, and production immutability. Pass →
  continue unattended through c20; fail → stop safely with preserved evidence.
- A new, **separately-rooted audited rerun** (`extend` subcommand) inherits only
  verified c1–c10 evidence from the c10 endpoints via hardlink (checkpoint) and
  read-only junctions (replay dirs). It writes only c11+ data beneath its own
  root and references the original shared iter236 anchor and c10 endpoint
  hashes. The failed c11/c12 outputs are preserved as
  `forensic_post_c10_unaudited_outputs` and excluded from the primary c20
  comparison.
- Legacy `run` callers keep the previous behavior; the audited extension
  declares `gradient_audit.required = true` in its manifest, so a plain `run`
  enforces the audit and `--gradient-audit off` is refused on it.


