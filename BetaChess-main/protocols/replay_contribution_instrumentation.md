# Replay-contribution instrumentation (behavior-neutral, default off)

Status: **IMPLEMENTED — not validated by a training run** (no training launched).

Purpose: make *realized* minibatch contribution observable — which source and
which self-play generation actually reached the optimizer, how often each row was
reused, and which source/age groups carried policy/value/moves-left loss — without
changing sampling, loss, optimizer, replay, or production behavior.

## 1. Origin provenance (neutral, additive)

Per-row immutable metadata added to `ColumnarData` (and carried into the batch):

| field | dtype | meaning |
|---|---|---|
| `origin_kind` | int8 | SELFPLAY=0, EXTERNAL=1, BOOK=2, SOLVED=3, UNKNOWN_LEGACY=4 |
| `origin_iteration` | int32 | self-play generation iteration; `EXTERNAL_SENTINEL=-1` / `UNKNOWN_SENTINEL=-2` otherwise |
| `provenance_resolution` | int8 | dedup survivor-rule outcome code |

`replay_age` is **never stored**; it is derived at consumption as
`current_training_iteration - origin_iteration` for self-play rows only. Fresh
self-play gets its current generation immediately; replay keeps its generation;
external/book/solved/unknown rows are never assigned a synthetic age.

Propagation is wired through `_slice_columnar`, `_concat_columnar`,
`_cap_columnar`, `apply_source_fraction_limits_columnar`, `dedup_columnar`, the
NPZ/row loaders, `BoardData`, `collate_sparse_batch`, and the trainer batch.

## 2. Dedup provenance rule

The default survivor rule is the historical one (`legacy_first`, unchanged
behavior). `replay_dedup_survivor_rule="freshest_selfplay"` is available and
selects: freshest self-play `origin_iteration` → canonical source priority →
stable input order. Aggregate counters are always recorded when tracking is on:

- `duplicate_rows_removed`
- `collisions_multi_origin_iteration`
- `legacy_survivor_not_freshest`

Enabling the freshest rule changes which duplicate's targets are retained and is
therefore treated as an explicit, separately-approved data change, not a default.

## 3. Realized draw + row reuse

`beta_chess/replay_contribution.py::RecordingBatchSampler` wraps the *final*
batch sampler and records the emitted index batches **before** yielding them
(RNG-free, no reordering; a batch sampler is iterated in the main process even
when `num_workers>0`, so it is worker-safe and prefetch-order independent).

## 4. Loss attribution

`ChessLoss.forward(..., return_per_example=True)` additionally returns *detached*
per-example `policy`/`value`/`moves_left`/`total` components. The scalar `loss`
used for backprop and the returned parts are unchanged (tested). The trainer
aggregates detached numpy sums against the batch's `sources` and origin metadata
**from the same batch**, so `num_workers>0` does not break alignment. Q is blended
into the value target, so it is attributed as value.

## 5. Configuration

```jsonc
"diagnostics": {
  "replay_contribution_enabled": false,       // default; one branch when false
  "replay_dedup_survivor_rule": "legacy_first" // or "freshest_selfplay"
}
```

Unknown `replay_dedup_survivor_rule` fails at load. Disabled mode emits no
diagnostics and materializes no origin arrays.

## 6. Artifacts (when enabled)

`diagnostics/replay_contribution/iter<N>/` within the run's working root:
`draw_contribution_by_source.jsonl`, `draw_contribution_by_generation.jsonl`,
`draw_contribution_by_age_bucket.jsonl`, `row_reuse_summary.jsonl`,
`loss_attribution_by_source.jsonl`, `loss_attribution_by_replay_age.jsonl`,
`provenance_collision_summary.json`, `replay_contribution_availability.json`,
`replay_contribution_schema.json`, `last_iteration_summary.json`.

Every report distinguishes: eligible-pool distribution, intended-sampler
distribution, realized-minibatch distribution, and loss-weighted contribution
distribution — never used interchangeably.

## 7. What remains unavailable

- Historical realized composition / per-row draws / source-age losses for the
  completed replay-horizon AB: `NOT_RECORDED` (cannot be reconstructed).
- Validation loss by source/age: `PARTIAL` (training batches instrumented;
  validation loop records draw/loss aggregates only for training).
- Cross-iteration row identity: dataset index is iteration-local reuse identity
  only; a stable cross-iteration row hash is out of scope.

## 8. Behavior-neutrality evidence

- Sampler emitted index sequence is byte-identical with the recorder on vs off
  (tested, legacy and quota paths).
- Zero extra RNG draws (`random.getstate()` unchanged; tested).
- `return_per_example` leaves loss value and gradients identical (tested).
- Disabled mode adds no origin arrays and one config branch.

## 9. Overhead

Counters use `np.bincount` / `np.add.at` over the emitted indices; loss uses
already-computed detached components. Target <1% to be **measured** on the
separately-approved validation run; not claimed until measured.

## 10. Proposed validation run (NOT executed)

Requires a scratch settings snapshot (not production `settings.json`) with
`diagnostics.replay_contribution_enabled=true`, a fixed anchor, and a 1–2
iteration budget (~10–20 minutes), output under
`diagnostics/replay_contribution/`. Because the replay-arm overlay validator only
permits replay keys, enabling diagnostics for a validation run needs a small,
separately-approved config-surface decision. No such run was launched.
