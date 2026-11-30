# Diagnostics orchestrator — remaining-gap matrix

Bounded build. The orchestrator (`tools/diagnostics_orchestrator.py`) reuses the
existing reporting infrastructure (`tools/diagnostics_report.py`) behind one
public entry point. It does NOT create a third reporting schema/generator.
Live instrumentation is incomplete until real integration is tested; no live
training, search evaluation, benchmarks, or production changes are part of this
build.

## Convention
- `IMPLEMENTED` — shipped and covered by lightweight tests.
- `STUB` — interface present, no real wiring; gap recorded explicitly.
- `GAP` — not addressed in this build; requires separate approval / owner work.

## Gap matrix

| Area | Status | What exists / what is missing | Owner / note |
|---|---|---|---|
| Public entry point (`collect`) | IMPLEMENTED | `DiagnosticsOrchestrator.collect()` + CLI `collect`; reads artifacts only by default | — |
| Reuse reporting infrastructure | IMPLEMENTED | Delegates to `tools/diagnostics_report.py` (`report()`); no new schema | — |
| Historical reporting (default) | IMPLEMENTED | `HistoricalCollector` reads existing artifacts; GAP/UNAVAILABLE w/ `missing_reason`; never launches probes/benchmarks | — |
| Authorized offline probes | STUB | `OfflineProbeCollector` present; skipped by default; `--enable-offline-probes` opt-in; probe execution deferred | activation_probe / weight_symmetry not wired |
| Live telemetry | STUB | `LiveTelemetryCollector` + `register_callback(event)` interface; NOT wired to trainer | owner of dirty files must register callback |
| Versioned measurement registry | IMPLEMENTED | `MeasurementRegistry` with id/family/collector/cost_tier/prerequisites/default_enabled | 9 defs registered |
| Result schema (availability, execution_status, health, comparability, origin, identities, cost, prerequisites, missing_reason) | IMPLEMENTED | `MeasurementResult.to_dict()` covers all fields; schema versioned `diagnostics_orchestrator_v1` | — |
| run + iteration + iteration range | IMPLEMENTED | `--iter`, `--iter-range`, `--all`; resolved from `training_lifecycle.jsonl` | — |
| early/middle/late windows | IMPLEMENTED | `_windows_for_iteration()` uses declared `optimizer_steps`/`exposure`; GAP when absent | never infers from missing rows |
| Correct tool mappings | IMPLEMENTED | replay contribution=provenance/exposure; filter symmetry≠effective weighting; search dashboards≠training diversity; checkpoint activations=reconstructed probes | documented in registry descriptions |
| Cheap continuous metrics | IMPLEMENTED | historical report cost tracked separately (`report_cost_ms`) | — |
| Bounded expensive collection | IMPLEMENTED | `--probe-budget-ms`, `--expensive-probe-max`; cost tiers distinct (report/probe/telemetry/training-slowdown) | no assumption JSON logging is near-zero |
| Reporter tests | IMPLEMENTED | `tests/test_diagnostics_orchestrator_reporter.py` (7 tests) | 17 total pass |
| Measurement correctness (fake events) | IMPLEMENTED | `tests/test_diagnostics_orchestrator_measurement.py` (10 tests) | windows, mappings, schema |
| Actual subsystem integration | GAP | wiring to trainer/data_loader/replay_contribution (all dirty/OQ-3, untouched) | requires owner coordination + separate approval |
| Live smoke validation | GAP | separately approved; not part of this build | fabricated telemetry excluded from coverage |
| root-noise / cache isolation | GAP | stub only; no cache-key instrumentation | recorded explicitly |
| backup signs | GAP | delegated to `tools/trace_lineage.py` (existing) | not re-implemented |
| virtual-loss cleanup | GAP | search backend (native_core/search); not instrumented here | recorded explicitly |
| actual weighted-loss reduction | GAP | requires training step; dirty files untouched | provenance/exposure only |
| device violations | GAP | probe-local requested-vs-actual device; not wired | recorded explicitly |
| update evidence | GAP | never inferred from missing log rows | GAP when declared steps absent |
| Preserve dirty files | IMPLEMENTED | `trainer.py`, `replay_contribution.py`, `data_loader.py` untouched | event/callback interface only |
| Preserve model mode/RNG/gradients/buffers/optimizer/caches | STUB | orchestrator stub mutates nothing; deliberately mutated probe-local state to be defined by owner | — |
| Commit task-owned changes separately | — | this build: new files + config/README edits only | separate commit |

## Boundaries respected
- No third reporting schema/generator.
- Default command never launches evaluation/probes/benchmarks.
- Dirty files (`trainer.py`, `replay_contribution.py`, `data_loader.py`) untouched.
- No live training / search evaluation / benchmarks / production changes.
