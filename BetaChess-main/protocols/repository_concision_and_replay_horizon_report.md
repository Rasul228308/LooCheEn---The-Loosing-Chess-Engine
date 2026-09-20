# Repository concision + replay-horizon workstream — final report

Final state: **DECISION_REVIEW_REQUIRED**

## 1. Repository cleanup summary

Machine-readable inventory (local):
`diagnostics/repository_cleanup_inventory.json` / `.md`.
Tracked policy: `docs/repository_retention_policy.md`;
executed decisions: `docs/repository_cleanup_decisions.md`.

- **Inventory:** 207 tracked files classified (113 ACTIVE_SOURCE, 37 ACTIVE_TEST,
  53 ACTIVE_PROTOCOL, 4 ACTIVE_DOC); all local top-level items classified.
- **Deleted:** 21 top-level Python/tool cache directories (`__pycache__`,
  `.pytest_cache`, `.ruff_cache`, `.mypy_cache`; 93 cache dirs identified) and 23
  stale empty directories. Nothing else.
- **Retained (indexed):** `experiments/`, `model_data/`, `datasets/`,
  `diagnostics/`, `logs/`, `runs/`, `eval_pgns/`, `test_results/`,
  `_project_support/`, `training_checkpoint.json.stage2_backup`.
- **Retained untouched:** all tracked source/tests/protocols/docs and the
  production `training_checkpoint.json`.
- **Tracked source removals:** none. No candidate satisfied the pre-delete rule
  (empty reference search + tests updated + clean test + replacement path), so
  dead/transitional candidates remain archive-only candidates.
- **Uncertain:** none.
- Experiment bundles are retained in place (absolute-path manifests/reports);
  moving them would break provenance and is documented as a policy exception.

## 2. Replay semantics

Full detail in `protocols/replay_semantics_and_capacity.md`.

- Replay lives on disk as `datasets/iter{K}/*.npz`, **retained indefinitely**.
- `training.max_replay_positions` (production `15000`) is a **loader-side RAM row
  budget** applied before fresh/external mixing and dedup — not disk, not
  deduplicated.
- Legacy selection is a random subset per generation under
  `keep_ratio = max(0, 1 - age*0.25)`, then a random global cap. No FIFO,
  no generation-aware retention, no source weighting, no disk eviction.
- Because the cap (15,000) is far below one observed fresh generation
  (~61,124 rows), **current replay is ≈0.25 of a single fresh generation**.
- A reporting mismatch was found and fixed: `pipeline._effective_replay_window()`
  reported the auto-plan `max_replay_positions` (≈47,095) while the loader capped
  at `training.max_replay_positions` (15,000). It now reports the loader's actual
  cap; no behavior changed.
- A generation-aware policy was implemented (`beta_chess/replay_capacity.py`,
  opt-in via `training.replay_generation_aware`, default off) with explicit
  global cap, optional per-generation quota, optional generation-count limit, and
  observed age buckets. The legacy loader is preserved exactly by default.

## 3. Measured capacity / memory / loader / dedup tradeoffs

Read-only preflight: `diagnostics/replay_capacity_preflight/`
(`capacity_preflight.csv/.md`, `recommended_large_replay_capacity.json`, plots).

All-position arm: 8 recent generations, fresh rows/generation median 61,124.

| candidate | global cap (rows) | retained generations |
|---|---|---|
| current | 15,000 | 0.245 |
| 1 generation | 61,124 | 1.0 |
| 3 generations | 183,372 | 3.0 |
| 4 generations | 244,496 | 4.0 |
| 6 generations (clamped) | 250,000 | 4.09 |

Benchmark at the recommended capacity (real shards, read-only): loaded 304,949 →
capped 244,496 → deduped 242,641 rows; load 11.8 s, cap 0.6 s, dedup 3.1 s
(total ≈15.5 s); ColumnarData RAM ≈986 MB (process RSS delta ≈1,266 MB).

## 4. Recommended large replay capacity

- **244,496 rows ≈ 4 recent generations**, hard ceiling 250,000 rows.
- Per-generation quota: none required now (generations near-equal); policy
  supports one if a generation dominates.
- Chosen by observed generation horizon and measured resource cost, not an
  arbitrary row count. The 6-generation option is RAM-clamped and adds no
  generations.

## 5. Exact one-variable replay experiment (design only)

Full design: `protocols/large_replay_experiment_design.md` / `.json`.

- **Fixed recipe:** all positions (`max_positions_per_game=0`), 8×128 SE(16),
  1000 games, reads 300, 6 epochs, LR 0.002, temp 1.0, batch 256, same source
  mix/lichess curriculum, same evaluators/holdout/book/probe/audit, no arena.
- **Shared anchor:** audited all-position c20 endpoint (iter256), sha256
  `dda0428a2320b2f721fd386c703a124b379c9bd3493c52f5e45def4f30389e49`.
- **Single changed variable:** replay horizon/capacity and its generation-aware
  retention policy.
- **Control:** legacy loader, cap 15,000. **Large replay:** generation-aware,
  cap 244,496, target 4 generations, newest-first.
- **Budget:** 10 iterations/arm; ≈3–5 h.
- **Primary endpoint:** final-checkpoint full-corpus paired book value accuracy
  (won/lost class-stratified, 10,000 resamples, seed 7).
- **Status:** `DESIGN_ONLY_PENDING_PREFLIGHT_RESULTS_AND_EXPLICIT_USER_APPROVAL`.

## 6. Performance path (plan only)

`protocols/performance_measurement_plan.md`: the largest unresolved self-play
cost is NN inference efficiency/host overhead (network inference ≈97% of profiled
worker time). The plan adds TT hit/miss counters, a callback-wait accumulator, and
a finer inference batch histogram, validated on `diagnostic_2iter`/`diagnostic_5iter`
(**NOT_STRENGTH_COMPARABLE**). No optimization implemented.

## 7. Explicit statement

No replay training experiment, bot/engine import, architecture scaling, adaptive
sampling, arena match, or performance optimization was launched. The large-replay
experiment is design-only pending explicit user approval.

## 8. Production verification and working-tree status

- Production `settings.json` unchanged: `max_positions_per_game = 0`,
  `max_replay_positions = 15000`.
- `tools/run_positions_ab.py verify` on the audited c20 experiment: frozen inputs
  and production root byte-identical.
- No training process active.
- Working tree contains only intended tracked changes (replay source/tests,
  protocols, docs) plus gitignored local artifacts.

Decision: **DECISION_REVIEW_REQUIRED**.
