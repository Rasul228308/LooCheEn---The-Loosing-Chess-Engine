# V4W code map and stop-gate audit (2026-12-14)

Read-only map of the v4w loop. Line numbers are from this session's tree
(HEAD `4dafff8` + session fixes). `REVIEW` marks a spot that needs a human
look before trusting it.

## 1. File map

### `diagnostics/v4w_loop.py` (loop driver)
Owns one round: data -> train -> checks -> arena -> decide, plus BEST state,
caps and the watchdog phase marker.
Key: `run` :112, `fatal_log_hit` :135, `allowed_log_hit` :166,
`LoopStop` :173, `validate_sidecar` :205, `write_phase` :226,
`ensure_round_data` :298, `round_overrides` :322, `build_env` :342,
`train_round` :370, `cheap_checks` :514, `best_metrics` :581,
`arena_round` :646, `decide` :688, `next_start_round` :748, `main` :754.

### `diagnostics/v4w_round_data.py` (pool builder)
Builds the human+oracle row pool for one round, gates it, writes
`round_<k>_data.json`. Oracle pool = METHOD B random descents over the
registry-approved Watkins trees (29,465 nodes/s measured on `easy12.done`, so
a 40M-node DFS pass is not viable); labels start at tree node 1, depth 1 =
WON for the side to move.
Key: `key_of_fen` :88, `digest` :92, `build_forbidden` :118,
`build_human_meta` :162, `allocate_human` :199, `oracle_rows_for_share` :239,
`_registry_entries` :245, `_train_trees` :255, `_child_indices` :265,
`sample_oracle` :278, `build_same_tree_holdout` :523,
`write_oracle_shard` :665, `run_gates` :703, `main` :908.

### `diagnostics/full_run5_driver.py` (6 x 5,000-step trainer driver)
Runs/resumes one 5,000-step segment, writes atomic model+sidecar+manifest,
runs the entry/probe/king probes.
Key: `_apply_overrides` :95, `_config` :201, `_worker` :405,
`_prepare` :578, `_dry_run` :673, `main` :692.

### `beta_chess/trainer.py` (training step, loss wiring)
`_optimizer_steps` reset :630, counters :636, non-finite grad-skip counter
:1190, per-1,000 `[grad-skip]` log :1253, metric dict :1920.
Loss math: `beta_chess/loss.py:180` (`legal_mass_lambda`), `:202` legal-mass
term. Oracle mixing: `beta_chess/oracle_mix.py:77` (`lambda_h=1.0`).
Human value weight: `beta_chess/human_loader.py:60` (`reliability * lambda_h`).

### `evaluation/arena_tournament.py` (600-game arena)
`--openings 150 --seeds-per-pair 2` -> 600 games; `--forced-root-fast-path`.
Key: `sample_validation_openings` :84, `summarize_pairing` :222,
`fit_bradley_terry` :280, `bootstrap_elo` :342, `_play_task` :422,
`run_tournament` :497, `main` :658.

### `evaluation/arena.py` (one game)
`play_eval_game` :55 (forced-root fast path :108), stats per side :72.

### `tools/v4w_watchdog.py` (10-min health watchdog)
`check` :329, `restart_args` :540, `restart_driver` :560, `act` :581,
`main` :618.

### `tools/bg_guard.sh`, `tools/start_v4w.sh`
Background-job gate (steps/s + MemAvailable) and one-line loop+watchdog
restart after WSL reboot.

## 2. Thresholds, magic numbers, hard-coded paths

| value | where | note |
|---|---|---|
| `KL_WEIGHT "0.3"` | v4w_loop.py:66 | recipe, do not change |
| `SEGMENTS 6` / `STEPS_PER_SEGMENT 5000` | v4w_loop.py:67-68 | 30k steps/round |
| `READS 400` | v4w_loop.py:69 | arena reads |
| `MAX_NEW_ROUNDS 30` | v4w_loop.py:70 | CLI cap overrides per run |
| `WALL_HOURS 48.0` | v4w_loop.py:71 | wall cap |
| `MIN_STEPS_S 6.0` | v4w_loop.py:72 | speed stop floor |
| `TOP_ROWS 768000` | v4w_loop.py:327 | oracle rows = 10% |
| `REPLAY_ROWS 6912000` | v4w_loop.py:329 | human rows |
| policy/value hard `+0.05`, WARN `+0.01` | v4w_loop.py:558-564 | allowed stop |
| king WARN `-0.03` | v4w_loop.py:568 | log-only |
| `BUCKET_TARGET 192000` | v4w_round_data.py:50 | 768k/4 ply buckets |
| `COLLECT_FACTOR 1.6` | v4w_round_data.py:51 | over-collect |
| `LAMBDA_H_ORACLE 0.105` | v4w_round_data.py:52 | 3.0/28.57 |
| `MAX_KEY_REPEATS 4` | v4w_round_data.py:234 | cap per FEN key |
| `TREE_WEIGHT_POWER 0.5` | v4w_round_data.py:235 | sqrt(node count) |
| `collect_seconds 1500`, `walks_cap 30M` | v4w_round_data.py:278 | method-B caps |
| `--oracle-share 0.05/0.10/0.20` | v4w_round_data.py:908 | 0.10 -> 768k of 7.68M |
| `BASE_SHA f0f958a1...502721` | full_run5_driver.py:77 | REVIEW: hard-coded full4 sha |
| `SIDECAR_SHA e375d904...` | full_run5_driver.py:79 | REVIEW: only the default base |
| `SIDECAR_STEPS 52000` | full_run5_driver.py:80 | default base only |
| `EXPECTED_ENTRY_CE 1.438111121` / `+-0.003` | full_run5_driver.py:82,458 | entry probe |
| `PROBE_ROWS 20000`, `PROBE_SEED 235` | full_run5_driver.py:83-84 | probe |
| `KING_ROWS 3553` | full_run5_driver.py:85 | king probe |
| `SPEED_MIN_STEPS_S 8.0` | full_run5_driver.py:90 | driver speed gate |
| `PROBE_ABORT_DELTA 0.01` (env, 0.05 here) | full_run5_driver.py:137 | F2 |
| `DEFAULT_OPENINGS 150`, `DEFAULT_READS 400` | arena_tournament.py:41-42 | |
| `DEFAULT_BOOTSTRAP 1000` | arena_tournament.py:44 | |
| `TAU 0.5`, `TEMP_PLIES 8` | arena_tournament.py:48-49 | opening temperature |
| `INTERVAL_S 600`, `TRAIN_DELTA_MIN 3000` | v4w_watchdog.py:49-50 | |
| `MAX_RESTARTS_PER_ROUND 2` | v4w_watchdog.py:51 | |
| util 40 / power 60 / mem 3000 | v4w_watchdog.py:423-429 | WARN only |
| MemAvailable 2000 / swap 4096 / disk 25 / temp 85 | v4w_watchdog.py:461-470 | hard |
| `/mnt/c` disk default | v4w_loop.py:98 | REVIEW: assumes C: mount |

### REVIEW spots
- `full_run5_driver.py:77-85`: default base shas/steps are full4-specific;
  the loop always passes `--base/--sidecar/--*-sha/--sidecar-steps`, so they
  are inert here but dangerous if the driver is run bare.
- `v4w_loop.py:98`: `disk_free_gb` hard-codes `/mnt/c`; repo may live on `/`.
- `v4w_loop.py:558-564`: hard-break compares against per-BEST cached metrics
  recomputed only when the BEST sha changes; a stale `best_metrics` would
  move the bar.
- `v4w_round_data.py:278`: method-B walks reuse earlier-round keys by design
  (overlap reported only); the ply 1-10 bucket has few unique lost rows, so
  that bucket leans on the 4-repeat cap. Watch `max_repeats` in the log.
- `v4w_round_data.py:253` (old DFS sampler): seeded at node-1 children with
  depth 1, which inverted the WON/LOST label; fixed in the method-B rewrite.
- `trainer.py:1190`: grad-skip counter is per-invocation, not global.
- `v4w_watchdog.py:329`: `check` trusts `loop_state.json` phase; a crashed
  driver leaves the last phase and the watchdog must use log age, not phase.

## 3. Stop-reason audit (F1)

Allowed stops are exactly the rows marked `yes`.

| reason | threshold | file:line | stops? |
|---|---|---|---|
| NaN/Inf loss, CUDA error, OOM in log | allowed hit | v4w_loop.py:135,166; 439 | yes |
| bad/missing BEST sidecar | no Adam/scaler | v4w_loop.py:205,374 | yes |
| candidate sidecar bad/missing | after train | v4w_loop.py:466 | no (crash/retry) |
| vs-random wins | `<90/100` | v4w_loop.py:570 | yes |
| steps/s segment | `<6.0` | v4w_loop.py:431 | yes |
| steps/s seg0+1 avg | `<6.0` | v4w_loop.py:446 | yes |
| driver speed gate | `<8.0` | full_run5_driver.py:90,241 | yes |
| policy CE validation | `> BEST+0.05` | v4w_loop.py:558 | yes |
| human value CE validation | `> BEST+0.05` | v4w_loop.py:562 | yes |
| segment probe CE | `> entry+0.05` (this run) | full_run5_driver.py:137,533 | yes |
| policy/value CE drift | `+0.01..0.05` | v4w_loop.py:560,564 | no (WARN) |
| king top-1 | `<-0.03` | v4w_loop.py:568 | no (WARN) |
| non-finite grad norm | any | trainer.py:1190 | no (skip+WARN) |
| grad-skip fraction | `>5%` | trainer.py:2010 | no (WARN) |
| round cap | `--max-new-rounds` | v4w_loop.py:787 | yes |
| wall cap | `48h` | v4w_loop.py:793 | yes |
| disk free | `<25GB` | v4w_loop.py:799 | yes |
| PAUSE file | exists | v4w_loop.py:804,398 | yes |
| two DEGRADE rounds | `hi<0` twice | v4w_loop.py:922 | yes |
| control stall rule | disabled by `--no-control` | v4w_loop.py:765 | no |
| any other exception | crash | v4w_loop.py:838 | no (exit 3, watchdog retry) |
| arena BREAK without hard_break | Elo missing | v4w_loop.py:854 | no (retry) |
