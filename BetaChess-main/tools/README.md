# tools/ — script index

Flat by design (minimal-repo; no package splits). Scripts are grouped by clear
traits below; each file stays flat but the table tells you where to look. Bulk
generated outputs never live in `tools/` — they go to `diagnostics/` or `logs/`.

| Group | File | Purpose |
|---|---|---|
| Runtime infra | `checkpoint_util.py` | checkpoint paths + crash/resume state |
| Runtime infra | `startup.py` | startup banner + legacy-model info |
| Runtime infra | `calibrate.py` | hardware/throughput calibration |
| Runtime infra | `perf_iteration.py` | per-iteration stage/perf ledger helpers |
| Runtime infra | `perf_monitor.py` | parallel GPU/CPU/RAM sampler |
| Runtime infra | `pause_monitor.py` | iteration pause advisories |
| Lineage/integrity | `trace_lineage.py` | checkpoint-hash chain continuity check |
| Lineage/integrity | `make_anchor.py` | content-addressed immutable checkpoint anchor |
| Lineage/integrity | `validate_shadow_sprt.py` | shadow-SPRT row-spacing validation |
| Lifecycle | `finalize_experiment.py` | junction/hardlink-aware scan + fail-closed verify/finalize/cleanup (dry-run default; policy in `protocols/experiment_output_lifecycle.md`) |
| Experiment harness | `run_positions_ab.py` | position-sampling A/B driver (prepare/run/eval/report/status/verify/backfill) |
| Experiment harness | `run_positions_ab_eval.py` | final paired-FEN + book bootstrap evaluations |
| Experiment harness | `ab_arm_report.py` | per-arm integrity/diversity report |
| Experiment harness | `confirm_preflight.py` | Phase-2.5 calibration/OC preflight (blocked result) |
| Experiment harness | `phase26_preflight.py` | Phase-2.6 fixed-budget OC preflight (blocked result) |
| Experiment harness | `phase27_discrimination.py` | Phase-2.7 evaluator-discrimination study |
| Experiment harness | `run_reads_ramp.py` | reads-ramp / temperature-sweep block driver |
| Experiment harness | `temp_sweep_report.py` | temperature-sweep arm summaries |
| Experiment harness | `ablate_mixtures.py` | offline source-mixture ablations |
| Experiment harness | `compute_continuation_thresholds.py` | pre-freeze deterioration thresholds from historical block variation |
| Experiment harness | `run_sample40_continuation.py` | monitored 60-iter sample40 continuation driver (prepare/run/status/verify/report/clean-smoke) |
| Experiment harness | `build_continuation_report.py` | snapshots arm dashboards into a per-iteration evidence bundle + charts |
| Experiment harness | `write_continuation_reports.py` | analytical md/json reports (thresholds/holdout/sampling/training) + bundle zip |
| Experiment harness | `book_posthoc_compare.py` | read-only full-corpus book comparison + CPU/GPU repeatability gates + paired bootstrap (P3A) |
| Experiment harness | `verify_p3a_regeneration.py` | compare original vs regenerated P3A canonical trees (P3A_REGENERATION_MATCH + mismatch class) |
| Analysis/eval | `architecture_report.py` | active config vs dataclass defaults vs checkpoint architecture verification |
| Analysis/eval | `activation_probe.py` | frozen-probe compact per-layer activation summaries (read-only) |
| Analysis/eval | `replay_data_report.py` | read-only replay/data-exposure measurement (age UNAVAILABLE, not estimated) |
| Analysis/eval | `performance_decomposition.py` | read-only stage + self-play subcomponent decomposition (per-worker medians; descriptive only, not an optimization decision) |
| Diagnostics | `generate_diagnostics.py` | default-all navigable diagnostics generator (tables/PNGs/manifests/availability/INDEX) |
| Diagnostics | `diagnostics_orchestrator.py` | bounded orchestrator reusing diagnostics_report.py behind one public entry point; historical-only by default, offline probes opt-in, live telemetry stub |
| Analysis/eval | `audit.py` | holdout + anchor/SPRT audit orchestrator |
| Analysis/eval | `audit_evaluator.py` | evaluator integrity audit |
| Analysis/eval | `benchmark_search_quality.py` | frozen search-quality suite scoring/compare |
| Analysis/eval | `validate_book.py` | Watkins corpus build + candidate scoring |
| Analysis/eval | `watkins_book.py` | Watkins proof-artifact decoder |
| Analysis/eval | `screen_eval_suite.py` | screen FENs into a strength-discriminating suite |
| Analysis/eval | `quality_gate_report.py` | per-iteration self-play quality-gate report |
| Analysis/eval | `data_window_report.py` | per-window data diversity report |
| Analysis/eval | `make_holdout.py` | frozen holdout builder |
| Analysis/eval | `plot_metrics.py` | poc_metrics line charts |
| Analysis/eval | `reliability.py` | value-head reliability/Brier |
| Analysis/eval | `error_slices.py` | value error by source/phase/side |
| Analysis/eval | `weight_symmetry.py` | duplicate-filter / lockstep-gradient detector |
| Analysis/eval | `loss_parity.py` | sparse-vs-dense loss parity fixture |
| Analysis/eval | `tiny_overfit.py` | tiny-overfit sanity check |
| Analysis/eval | `p4_c20_causal_diagnosis.py` | read-only causal diagnosis of the audited c20 matched experiment (coverage/value/replay/gradient/activation/performance) |
| Analysis/eval | `replay_capacity_preflight.py` | read-only replay capacity/generation preflight (memory/loader/dedup cost; recommended generations) |
| Analysis/eval | `replay_horizon_report.py` | consolidated read-only tables/plots/report for a replay-horizon AB run |
| Analysis/eval | `replay_exposure_report.py` | real training/replay exposure + normalized gradient/non-finite rates (flags un-instrumented metrics) |
| Play/vis shims | `play.py` | play against / self-play a model |
| Play/vis shims | `activation_analysis.py` | activation statistics figures |
| Superseded (archive candidates) | `bench_data.py` | legacy loader micro-bench (superseded by columnar path) |

Conventions: run as `python -m tools.<name>` from the repo root so imports
resolve; tools never hardcode absolute paths. See `tools/repo_cleanup_plan.md`
for the disposition of superseded/transitional scripts.

## Replay-age provenance (P4 extension)

`beta_chess/replay_provenance.py` records the observed provenance of the replay
window per training iteration: insertion iteration, selection iteration,
generator checkpoint hash (where the arm's own `training_lifecycle.jsonl`
corroborates it), current/replay/external classification, effective keep ratio,
and rows entering/retained by the replay cap. Records are written once per
iteration, atomically, to `datasets/iter<N>/_replay_provenance_sources.jsonl`
(gitignored), and a compact summary is embedded in `training_lifecycle.jsonl`.

- Age is `selection_iteration - insertion_iteration` in iterations; buckets are
  `current` (0), `1-2`, `3-5`, `6-10`, `11+` (exact boundaries in
  `AGE_BUCKETS`).
- Age is authoritative ONLY for newly instrumented rows. Legacy groups with no
  corroborating lifecycle row are marked `LEGACY_AGE_UNAVAILABLE` and their age
  is never estimated from directory names or file timestamps. External rows are
  `NOT_APPLICABLE_EXTERNAL` (not iteration-indexed).
- The recorder is default-on (`BETACHESS_REPLAY_PROVENANCE=1`); set `=0` to
  disable. It is observational only: it never changes row selection, the replay
  cap, source weights, or ordering (tested by
  `tests/test_replay_provenance.py::LoaderIntegrationTests`).
- The diagnostics family is `--replay_age` in `tools/generate_diagnostics.py`
  (`tables/replay_age_per_iteration.csv`, `plots/replay_age.png`,
  `reports/replay_age.md`, availability matrix row `replay_age_distribution`).

## Performance decomposition (P4 Phase C; measurement only)

`python tools/performance_decomposition.py --source-dir <arm_root> [--source-dir
<arm2>] [--run-id <id>]` reads `perf_iteration_*.jsonl` and
`datasets/iter*/_perf_worker_*.json` and writes `tables/*.csv|.json`,
`reports/performance_decomposition.md`, and `plots/*.png` **only beneath the
requested run root**.

- Stage medians rank self-play / training / benchmark / shadow-SPRT wall time.
- Self-play is decomposed with **per-worker medians** because workers run in
  parallel: an iteration's self-play wall is `max(worker_wall_s)`, so phases
  summed across workers are parallel aggregate work, reported separately
  (`phase_seconds_summed_across_workers_median`), never as wall time.
- Throughput (`nn_evals_per_s`, `mcts_reads_per_s`, `positions_per_s`) is a
  per-iteration rate: that iteration's work over that iteration's slowest
  worker wall, median across iterations. `*_total` fields sum across
  iterations.
- Dimensions that existing telemetry does not record (leaf-dedup rate, TT
  hit/miss, GPU/CPU utilization, discrete native->Python dispatch wait) are
  reported as explicit `UNAVAILABLE`/`PARTIAL` entries with reasons — never
  estimated.
- Interpretation rule: the profiler is descriptive evidence. Measured
  bottlenecks do not justify an optimization; the combined MCTS+NN figure does
  not prove that Rust search or NN inference alone is the bottleneck, and no
  optimization is performed in this pass.

Pre-commit: the Git root is the OUTER folder and tracked source lives under
`BetaChess-main/`. `.pre-commit-config.yaml` (repo root) pins the ruff hook
(ruff v0.15.21, line-length 120) and is the enforced lint gate. Black is NOT
enforced because the tracked codebase is not black-formatted; run it manually
on new files. Setup/fallback:

```
python -m pre_commit install --overwrite --install-hooks   # one-time
python -m pre_commit run --all-files                       # full lint
```

If a hook was generated on Windows, it can carry CRLF line endings and a
Windows Python path; Git then fails with `cannot exec '.git/hooks/pre-commit'`.
Reinstall with `--overwrite` from the Linux/WSL virtualenv, confirm the hook is
an LF script (`file .git/hooks/pre-commit`), and run one validation commit
without `--no-verify`.

Offline fallback (hook envs cannot be built): run `python -m ruff check` on
changed files. Do not commit with `PRE_COMMIT_ALLOW_NO_CONFIG=1`.

## Generation-aware replay capacity (P4 replay-horizon)

`beta_chess/replay_capacity.py` is the pure, tested generation-aware capacity
policy (`tests/test_replay_capacity.py`): newest-generation-first selection under
an explicit global cap, an optional per-generation quota, and an optional
generation-count limit, with age buckets `current`, `1-2`, `3-5`, `6-10`, `11+`.
`beta_chess/data_loader._load_replay_generation_aware` wires it into replay
loading behind the opt-in `training.replay_generation_aware` flag; the legacy
loader is unchanged by default. See `protocols/replay_semantics_and_capacity.md`.
