# Replay semantics and capacity (P4 replay-horizon workstream)

Status: **frozen for the design-only large-replay experiment** (no training launched).

## 1. Where replay lives and what the cap means

| layer | location | what the number means |
|---|---|---|
| On-disk generation | `datasets/iter{K}/*.npz` written by self-play for iteration K | Raw fresh self-play positions for that generation. **Retained forever**; no disk eviction. |
| Loader selection | `beta_chess/data_loader.load_some_previous_games` | Walks generations newest-first, randomly keeps a `keep_ratio = max(0, 1 - age*0.25)` share of each generation's shards, concatenates, then randomly caps the running result at `training.max_replay_positions`. |
| Loader cap | `training.max_replay_positions` (production `15000`) | **Rows resident in RAM** after replay loading, *before* fresh/external mixing, dedup, or training. Not disk, not deduplicated. |
| Trainer | `beta_chess/trainer.train` | Fresh slice + replay, cap to `max_train_positions`; add external (lichess) under curriculum fractions; cap to `max_train_positions`; dedup by exact state bytes. |

Key semantics:

- `max_replay_positions` = loader-side **RAM row budget** for self-play replay.
- Eviction/selection is **random subset per generation under a geometric keep-ratio**,
  not FIFO, not generation-aware, and not source-weighted. There is no explicit
  per-generation quota and no explicit global generation count.
- The legacy keep-ratio gives an implicit horizon of ~4 generations (ratio hits 0
  at age 4). Because the global cap (15000) is far below one observed fresh
  generation (~61,000 rows), the **cap, not the keep-ratio, is the binding
  constraint**: current replay is ≈0.25 of a single fresh generation.
- Replay rows do retain generator provenance after loading: the per-group
  `_replay_provenance_sources.jsonl` records insertion iteration, source class,
  effective keep ratio, rows loaded/retained, and generator checkpoint hash where
  the arm's own lifecycle corroborates it.
- **Reporting mismatch (documented):** `pipeline._effective_replay_window()` used
  the auto ResourcePlan's `max_replay_positions` (RAM-derived, e.g. 47095), while
  the loader actually caps at `training.max_replay_positions` (15000). The plan
  value was assigned to a non-existent `DataSettings.max_replay_positions` field
  and never read. `_effective_replay_window()` is corrected to report the value
  the loader uses. No behavior was changed by this fix.

## 2. Generation-aware policy (implemented, opt-in)

`beta_chess/replay_capacity.py` (pure, tested; see `tests/test_replay_capacity.py`):

- `age_bucket(age)` → `current`, `1-2`, `3-5`, `6-10`, `11+`.
- `select_generation_aware(generations, current_iteration, global_cap, per_generation_cap, max_generations)`
  selects newest-generation-first under an explicit global cap, an optional
  per-generation quota, and an optional generation-count limit; deterministic.
- `capacity_for_generations(fresh_rows_per_iter, target_generations, hard_max)`
  expresses capacity in recent generations and clamps to a measured RAM-safe ceiling.

Loader integration (`beta_chess/data_loader._load_replay_generation_aware`, opt-in
via `training.replay_generation_aware`): newest generation first, each generation
taken in full up to `training.replay_per_generation_positions`, stopped at
`training.replay_target_generations` and the shared `training.max_replay_positions`
global cap. **Default `replay_generation_aware = False` preserves the legacy
loader exactly** (verified by dispatch tests).

## 3. Capacity preflight (read-only, measured)

Tool: `tools/replay_capacity_preflight.py`. Local outputs:
`diagnostics/replay_capacity_preflight/` (`capacity_preflight.csv`,
`capacity_preflight.md`, `recommended_large_replay_capacity.json`,
`plots/replay_age_baseline.png`, `plots/replay_memory_loader_cost.png`).

Observed all-position arm (`control_all_positions`, audited c20 run): 8 recent
generations, fresh rows/generation median **61,124** (min 60,417 / max 61,466).

| candidate | global cap (rows) | retained generations | selected rows |
|---|---|---|---|
| current | 15,000 | 0.245 | 15,000 |
| 1 generation | 61,124 | 1.0 | 61,124 |
| 3 generations | 183,372 | 3.0 | 183,372 |
| 4 generations | 244,496 | 4.0 | 244,496 |
| 6 generations (clamped) | 250,000 (hard max) | 4.09 | 250,000 |

Benchmark of the recommended capacity on real shards (read-only):
loaded 304,949 rows → capped 244,496 → deduped 242,641;
load 11.8 s, cap 0.6 s, dedup 3.1 s (total 15.5 s);
estimated ColumnarData RAM **986 MB** (process RSS delta 1,266 MB).

## 4. Recommended large replay capacity

- **Global cap: 244,496 rows ≈ 4 recent generations** at the observed fresh size.
- Hard ceiling: 250,000 rows (RAM-safe; ≈1.0 GB ColumnarData for the replay
  portion, well within the measured budget).
- Per-generation quota: none required at present (generations are near-equal in
  size); the policy supports a quota if one generation ever dominates.
- Rationale: capacity is chosen by observed generation horizon and measured
  resource cost, not an arbitrary row count. The 6-generation option is clamped
  by the RAM ceiling and therefore does not add generations.

## 5. Required replay design (for the approved experiment)

- Generation-aware newest-first retention with an explicit global cap.
- Optional explicit per-generation position quota.
- Observed age in iterations for every newly instrumented replay row; buckets
  `current`, `1-2`, `3-5`, `6-10`, `11+`.
- Source-aware provenance and source-weight preservation.
- Replay-age histogram and source/age contribution in every experiment report.
- `LEGACY_AGE_UNAVAILABLE` for pre-provenance data (never estimated).
- No implicit replay policy change hidden inside cleanup or capacity work; the
  generation-aware path is opt-in and the default is unchanged.

## 6. Safety

No replay store, dataset, checkpoint, dashboard, report, or production file was
mutated by the capacity work. The preflight only reads and slices shards in
memory. Production `settings.json` remains `max_replay_positions = 15000` and
`max_positions_per_game = 0`.

## 7. Configuration contract (activated)

Final typed fields (`config.TrainingSettings`), all backward compatible (missing
keys resolve to defaults; unknown settings keys are ignored by the existing
`_filter_for_dataclass` loader):

| field | default | meaning |
|---|---|---|
| `max_replay_positions` | `0` (prod `15000`) | global loader row cap |
| `replay_generation_aware` | `false` | enable generation-aware selection |
| `replay_recent_generation_count` | `0` | TOTAL generation directories retained, **including the newest** (4 = newest + 3 preceding) |
| `replay_per_generation_positions` | `0` | optional per-generation quota (0 = whole generation) |
| `replay_hard_max_positions` | `250000` | safety ceiling for the global cap |
| `replay_selection_seed` | `0` | seed for reproducible within-generation selection |
| `replay_allow_above_hard_max` | `false` | explicit override to exceed the ceiling |
| `replay_generation_fallback_legacy` | `false` | explicit documented fallback when no generations are found |

Load-time validation (`config.load_config`):

- `replay_selection_seed` must be >= 0.
- `max_replay_positions` must not exceed `replay_hard_max_positions` unless
  `replay_allow_above_hard_max=true` (fail closed).
- When `replay_generation_aware` is enabled, `replay_recent_generation_count` must be
  >= 1 and `max_replay_positions` must be > 0.- Disabled generation-aware mode is not validated and retains legacy behavior
  exactly.

Loader behavior under generation-aware mode (`_load_replay_generation_aware`):

- newest-generation-first, up to `replay_recent_generation_count` directories TOTAL
  (including the newest);
- each generation taken whole up to `replay_per_generation_positions`;
- global cap = `resolve_capacity(max_replay_positions, replay_hard_max_positions,
  replay_allow_above_hard_max)`; effective rows never exceed the ceiling;
- within-generation subsampling uses `random.Random(replay_selection_seed)`
  (`_cap_columnar(..., rng=...)`), so fixed input + fixed seed gives identical
  selected rows;
- if no generations are found, fails closed with a clear error unless
  `replay_generation_fallback_legacy=true`, in which case it prints a warning and
  takes the legacy path.

Legacy mode (`replay_generation_aware=false`) is byte-for-byte unchanged: the
`rng` default in `_cap_columnar` is the module-level `random`, and the legacy loop
is untouched.

Activation evidence: `protocols/large_replay_activation_config.json` and
`diagnostics/replay_capacity_preflight/activation_preflight_2026-09-20/`.

