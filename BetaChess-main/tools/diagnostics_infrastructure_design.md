# Diagnostics infrastructure design (Step 2) — tracked

## Objective
One deterministic generator, `tools/diagnostics_report.py`, that consumes only
immutable logs and writes human-readable artifacts under `diagnostics/`:

```
diagnostics/
  visuals/<family>/<family>.png     # bulk figures in one-click typed subfolders
  reports/<family>/<family>.{json,md}
  reports/overview.json             # availability + produced artifacts for the view
  archive/                          # Step-1 gitignored historical artifacts + manifest
```

No generator run mutates training/evaluation/production state.

## Views
- `--iter N` (single iteration),
- `--rolling N --window 10` (rolling 10-iteration window ending at N; window configurable),
- `--block START END` (configurable contiguous block),
- `--all`.

## Inputs (immutable logs only)
`training_lifecycle.jsonl` (per-head losses, train/val gaps, grad norms, entropy/
support, dedup, source counts), `book_validation_dashboard.jsonl` (value_accuracy,
win_move_top5), `search_quality_dashboard.jsonl` (policy CE/KL/overlap/regret/value
joined to iterations via the lifecycle candidate hash), and
`perf_iteration_{i}.jsonl` stage seconds. Point `--source-dir` at the Step-1
archive (`diagnostics/archive/dashboards_jsonl`) for historical views.

## Families (each emits JSON + MD always; PNG when matplotlib is available)
- **training dynamics**: total/per-head train & val loss, gaps, grad norm,
  entropy/support, dedup counts.
- **external strength**: book value_accuracy + win_move_top5; frozen-suite
  CE/KL/value_error/overlaps.
- **data distribution**: external/replay counts, before/after-dedup rows.
- **game/search behavior**: perf stage seconds (selfplay/train/bench/gate …).
- **resource**: GPU/RAM/CPU stage/resource series when the source log is present.
- **activation/gradient & reliability**: marked explicitly "not available" with a
  reason until `runs/iter*/activations.jsonl` and per-candidate
  `tools/reliability.py` outputs are wired as sources (never silently absent).

## Availability semantics
Every family reports `metrics_with_data` and, when empty, an explicit `reason` in
`overview.json` — a family with no data is visible, never dropped.

## Navigation conventions (from Step 1)
Lean parent folders; high-cardinality outputs (PNGs, report files) live one level
down in typed subfolders; no orphan directories.

## Future wiring (deferred, separate)
- `general.output_root` / `BETACHESS_OUTPUT_ROOT` so writers target
  `diagnostics/visuals|reports` directly.
- activation/gradient source (TensorBoard-style JSONL per iteration) and
  reliability/error-slice JSON sources.
