# Fast-feedback and future performance measurement plan (P4)

Status: plan only. **No optimization is implemented in this pass.**

## Basis

The c20 read-only diagnosis and the per-iteration worker profiler show network
inference dominating measured MCTS worker time (≈97% of profiled worker time,
≈257 s median per c1–c10 iteration). The combined MCTS+NN figure must not be
presented as proof that Rust search or NN inference alone is the bottleneck.

## Largest unresolved subcomponents (measured telemetry gaps)

The worker profiler records these phases: `network_inference`, `terminal_check`,
`select_leaf`, `batch_encode`, `expand_legal_actions`, `child_copy_push`,
`expand_priors`, `backup`, `best_move`, plus an `infer` block
(`batch_mean/p50/p90/max`, `batch_fill_vs_configured_max`, `forward_ms_mean`,
`h2d_ms_mean`, `d2h_ms_mean`). Still unavailable:

- native tree traversal time as a distinct cost (currently only approximated by
  the sum of `select_leaf` + `expand_*` + `child_copy_push` + `backup`);
- callback wait time between native search and Python inference;
- leaf deduplication cost;
- TT hit/miss rates;
- GPU/CPU utilization per phase;
- a separate self-play-vs-training wall split.

## Measurement plan (one narrowly scoped probe)

Target the largest plausible unresolved cost: **NN inference call efficiency and
host-side overhead inside `network_inference`**, because it dominates and the
existing `infer` block already exposes batch utilization (`batch_mean`,
`batch_fill_vs_configured_max`) and forward latency.

Probe design (instrumentation only, no behavior change):

1. Add bounded counters (per iteration) for native TT hits/misses and total leaf
   evaluations, written into the existing `_perf_worker_*.json` record.
2. Record a callback-wait accumulator around the native→Python inference
   hand-off (wall time spent waiting to submit/collect a batch).
3. Persist the existing `infer` batch-size histogram at finer resolution
   (p50/p90/p99/max and a small histogram) alongside `forward_ms_mean`.
4. Re-run the existing diagnostic profiles (`diagnostic_2iter`, `diagnostic_5iter`)
   to validate the probe; explicitly marked **NOT_STRENGTH_COMPARABLE**.

Acceptance for the probe: counters are populated, add < 1% iteration overhead,
and do not change search order, caps, or recipe semantics.

## Rule for any later optimization

Any optimization must (a) begin with a measured bottleneck from the probe above,
(b) change one variable, (c) preserve evaluator/recipe semantics, and (d) be
validated on a diagnostic profile before it may affect a controlled strength
experiment. No optimization is authorized by this plan.

## Diagnostic profiles

`diagnostic_2iter` and `diagnostic_5iter` remain available for future
instrumentation and performance checks and stay explicitly marked
**NOT_STRENGTH_COMPARABLE**.
