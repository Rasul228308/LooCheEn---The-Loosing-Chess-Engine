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
| Diagnostics | `generate_diagnostics.py` | default-all navigable diagnostics generator (tables/PNGs/manifests/availability/INDEX) |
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
| Play/vis shims | `play.py` | play against / self-play a model |
| Play/vis shims | `activation_analysis.py` | activation statistics figures |
| Superseded (archive candidates) | `bench_data.py` | legacy loader micro-bench (superseded by columnar path) |

Conventions: run as `python -m tools.<name>` from the repo root so imports
resolve; tools never hardcode absolute paths. See `tools/repo_cleanup_plan.md`
for the disposition of superseded/transitional scripts.

Pre-commit: the Git root is the OUTER folder and tracked source lives under
`BetaChess-main/`. `.pre-commit-config.yaml` (repo root) pins the ruff hook
(ruff v0.15.21, line-length 120) and is the enforced lint gate. Black is NOT
enforced because the tracked codebase is not black-formatted; run it manually
on new files. Setup/fallback:

```
python -m pre_commit install --install-hooks   # one-time
python -m pre_commit run --all-files            # full lint
```

Offline fallback (hook envs cannot be built): run `python -m ruff check` on
changed files. Do not commit with `PRE_COMMIT_ALLOW_NO_CONFIG=1`.
