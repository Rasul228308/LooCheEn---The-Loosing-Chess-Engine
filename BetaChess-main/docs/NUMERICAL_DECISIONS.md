# Numerical Decision Register

Status: living register. This is the canonical index of consequential numeric
choices used by the human Antichess preflight and the active config. It does
not grant approval; `NO EXPLICIT APPROVAL` means exactly that.

Scripts that consume these values must point here in their header. At present
the pointers are in `prepare_human_v2.py`, `human_pool.py`, `actual_loss.py`,
`checkpoint_preflight.py`, `build_pool_v2.py`, `preflight_smoke.py`, and
`g3_prototype.py`. Status values: `proposed` = not executed; `implemented` =
code exists but not necessarily run; `executed` = run with the recorded result.
No row below has explicit approval merely because it is implemented/executed.

Effective repo settings still come from `config.py` + `settings.json`.
CLI/runtime overrides win where `cfg.runtime` exposes them. External preflight
scripts currently keep local constants because the relevant config fields are
owned by concurrent work; those constants are listed here rather than silently
promoted to defaults.

## Human admission / data

| Name (unit) | Old -> current/proposed | Location / precedence | Status | Evidence / classification | Source / impact |
|---|---|---|---|---|---|
| Minimum average rating | 1500 | `prepare_human*.py` `CONFIG`; not repo config | implemented | user requirement | user-facing admission |
| Speed definition | initial-clock `<60` -> estimated `initial + 40*increment` | `prepare_human_v2.py`; `speed_definition.py` | implemented | external rule: Lichess FAQ (https://lichess.org/faq#time-controls), retrieved 2026-11-02 | restored 14,260 Bullet games; 20 Blitz->Rapid |
| Speed boundaries (s) | 29 / 179 / 479 / 1499 | `speed_definition.py` | implemented | external rule | Ultra / Bullet / Blitz / Rapid / Classical |
| Account-name matching | exact case -> Unicode `casefold()` for all new builds | `tools/human_preflight/monthly/account_norm.py`; used by P1 selector, top-stratum builder/masks | approved 2026-11-23 | Lichess usernames are case-insensitive; exact matching hit only 17/50 accounts (238,904 rows vs 699,231 casefold rows) | `--legacy-exact-accounts` reproduces pre-fix builds; mixed-case names now match |
| Admitted speeds | bullet, blitz | `prepare_human_v2.py` | implemented | user requirement + external definitions | 22,846 accepted games |
| UltraBullet | exclude | `exclude_speeds=['ultra']` | implemented | user requirement | 5,068 old ultra reclassified by estimate |
| Rapid/classical | quarantine | `quarantine_speeds` | implemented | user requirement | 22 rapid quarantined |
| Per-game position cap | 120 | `prepare_human*.py`, `human_pool.py` | implemented | agent-chosen; no explicit approval | 2,010 capped positions in v2 |
| Train/validation split | 0.85/0.15 | `CONFIG['train_fraction']`, salt `antichess-human-supervised-v1-20261101` | implemented | agent-chosen; no explicit approval | 19,474/3,372 games |
| Acquisition accounts | 50 top non-BOT | `acquisition_plan.json` | executed | user-authorized bounded tranche | selection bias documented |
| Max games/positions/bytes | 25,000 / 5,000,000 / 1.5 GiB | `acquisition_plan.json`, `prepare_human*.py` | executed/implemented | agent-chosen bound | v2 24,635 games / 1.15M positions / 64 MB gz |
| API spacing / 429 / reserve | 1.5 s / >=60 s / 80 GiB | `acquire_human.py`, plan | executed | agent-chosen safety + Lichess rule | no 429 evidence recorded |
| Opening overlap windows | 4-ply, 8-ply | `analyze_overlap.py` | measured | agent-chosen diagnostic | 1,026 / 4,510 overlapping prefixes v2 |
| Frozen eval set | 192 positions, 160 keys | `build_clean_v2.py` | measured | existing evaluation inputs | 5 keys / 5,605 train rows dropped v2 |

## Weights, loss, and sampling

| Name (unit) | Old -> current/proposed | Location / precedence | Status | Evidence / classification | Source / impact |
|---|---|---|---|---|---|
| Policy/value/Q/moves-left loss coefficients | 1.5 / 0.5 / 0.25 / 0.2 | `config.TrainingSettings` | inherited active config | existing repo decision | Q/moves-left set 0 in preflight contract |
| Human rating factors | 0.50 / 0.75 / 1.00 / 0.25 below 1500 | preflight contract | proposed | user-proposed initial factors; not validated | policy weights mean 0.5482 in v2 clean |
| Human length factors | 0.40 / 1.10 / 1.00 | preflight contract | proposed | user-proposed initial factors | <25 / 25-49 / >=50 full moves |
| Human speed factors | 0.70 bullet / 1.00 blitz | preflight contract | proposed | user-proposed initial factors | rapid/classical quarantined |
| Human value `lambda_h` | 0.02 / 0.035 / 0.05 | `actual_loss.py` default 0.035 | proposed | agent-selected sweep; no approval | gradient monotone in synthetic test |
| Human outcome reliability | 1.0 normal; 0.5 resign/timeout and 0.5 human-vs-bot opponent | `weight_resolver_v2.py` | implemented | agent-chosen; no approval | v2 value weights 1.0/0.5 = 778,624/198,903 rows |
| Human-vs-bot handling | human side only; bot-mover rows excluded; bot-vs-bot rejected | `prepare_human_v2.py` | implemented | user requirement | v2 human-vs-bot games 0 |
| Oracle value `lambda_o` | defined by loss share | `actual_loss.py` | proposed | agent-selected: oracle rows get enough weight to make up ~half of value loss | cap of 5 repeats per position; policy weight 0 for oracle rows |
| Oracle row quota | 10% / max 25 per 256 | audit contract | proposed | agent-derived from safe bound | 25/256 = 9.765625% |
| Oracle policy weight | 0 for oracle rows (no human move label); human rows keep normal policy loss | `human_loader.py` | proposed | oracle rows have no human move label; policy doesn't drift | |
| Oracle family caps | 8 rows/family/batch, 20%/1024-batch window, min 5 families | audit contract | proposed | agent feasibility rule | multi-family mode only |
| Value-only training | two arms: (1) freeze trunk/policy head, train only value head; (2) leave trunk free; control arm: plain continued training on human data | `trainer.py` | proposed | evaluates whether gain comes from oracle rows or just more steps |
| Fresh/replay row fraction | 0.80/0.20 | `build_pool*.py`, `human_pool.py` | implemented | agent-chosen; no explicit approval | row-level, not fresh-game-level |
| Sampling seed | 235 | `build_pool*.py`, `human_pool.py` | implemented | agent-chosen; no explicit approval | deterministic manifests |
| Pool capacity | 50k games / 5M positions / 2 GiB | `human_pool.py` | implemented | agent-chosen | v2 actual 19,474 games / 977,527 rows |
| Batch/accum/epochs | 256 / 1 / 1 | `config.py`; user one-epoch rule | proposed/implemented | user: one epoch; batch inherited | 469 updates/120k rows |
| Training positions/iteration | 120,000 | `build_pool*.py` | proposed | agent-chosen bound | 360k presentations / 3 iters |
| Replay pool max | 15,000 (old self-play) | `config.TrainingSettings` | superseded | old config, not used by human pool | human replay is separate |
| Source quotas selfplay/lichess | 0.15/0.35 | `config.DataSettings` | superseded for human-only | old config | not active in preflight |
| King-promotion mapping | K aliased to Q -> distinct planes 56-58 | `encoding.py`, `native_core/src/movegen.rs` | implemented; **PENDING OWNER REVIEW** | derived from 4672-action constraint; no action-space expansion | 4,518 played K promos round-trip v2; 0 duplicate masks |
| WDL class order | `[win, draw, loss]` | `loss.py`, `actual_loss.py` | inherited | existing model semantics | `+1 -> 0`, `-1 -> 2` |
| Legal-mask CE | renormalize legal probability mass | `actual_loss.py` | standalone tested | agent implementation | target illegal/zero mass fail closed |


## Proposed Lichess monthly-dump acquisition (2026-11-20)

Status: **proposed, not approved, not downloaded**. Evidence and the full plan
are in `docs/LICHESS_MONTHLY_ACQUISITION_PLAN.md`. Sample is an 8 MiB HTTP
range prefix of the 2026-10 antichess dump: 38,565 games.

| Name (unit) | Value | Location / precedence | Status | Evidence / classification | Source / impact |
|---|---|---|---|---|---|
| Monthly dump admission rate | 0.766 | plan doc | proposed | measured sample 29,539/38,565; 95% CI ~76.2-77.0% | planning factor |
| Monthly dump sample | 8 MiB / 38,565 games | plan doc | executed (read-only inspection) | 2026-10 prefix | no full dump stored |
| Dump dedupe factor | 0.03 | plan doc | proposed | 859/29,539 admitted sample IDs already in API set (2.9%) | planning factor |
| Dump tier P1 | 2026-10; 100k games / 6M positions / 128 MiB | plan doc | proposed | agent-chosen bound | ~321k admitted before cap |
| Dump tier P2 | 2026-08..10; 250k games / 15M positions / 384 MiB | plan doc | proposed | agent-chosen bound | ~943,200 admitted before cap |
| Dump tier P3 | 2025-11..2026-10; 600k games / 36M positions / 1.25 GiB | plan doc | proposed | agent-chosen bound | ~3,574,800 admitted before cap |
| Dump per-game position cap | 120 | plan doc | proposed | inherited from v2 | unchanged |
| Account-holdout salt | `heldout-account-v2-20261120` | plan doc | proposed | agent-chosen | stable across future accounts |
| Account-holdout bucket | sha256 first 8 hex mod 20 == 0 | plan doc | proposed | ~5% of accounts | 104/2,099 v2 accounts; 8.3% v2 games |
| Account-holdout game rule | either player held out | plan doc | proposed | union rule; both-held-out stays eval | 1,895 v2 eval games; 2,952 sample eval games |
| Dump game-level split | 0.85/0.15 within neither-held-out games | plan doc | proposed | inherited v2 ratio | evaluation-only account split stays separate |
| API-set role | external account-held-out check; excluded from dump training | plan doc | proposed | user requirement | 50 accounts; 1,388/29,539 sample games involve them |
| Dump request policy | one at a time; >=60 s after 429; verify SHA-256 | plan doc | proposed | safety | no bulk download executed |


## 2026-10 full-month observations and P1 selection (2026-11-20)

Status: observations executed; selection and split choices **proposed, not approved**.
Evidence: `docs/LICHESS_MONTHLY_ANALYSIS_2026-10.md`.

| Name (unit) | Value | Location / precedence | Status | Evidence / classification | Source / impact |
|---|---|---|---|---|---|
| P1 file size / SHA-256 | 90,524,336 B; `181465b6bd08c9360d2027786650cf5e8e07696e002dad52dbbec90e12bd20b9` | monthly/2026-10 | executed | one GET; no published checksum (404) | full zstd decode, 0 parse errors |
| P1 selection / split | 99,969 games; T 91,300, V1 8,547, V2 122; T train 77,739 / val 13,561 | `docs/reports/monthly_p1_2026-10/selection_summary.json` (full selection is generated, gitignored) | proposed | 5% account holdout salt `heldout-account-v2-20261120`; game salt `monthly-p1-game-split-v1-20261120` | distinct accounts 9,131 |
| Full-month admission | 0.75060 (314,739 / 419,316) | analysis doc | executed | full parse; excludes Abandoned and bot-vs-bot | 314,740 pass filters; 1 has unusable result |
| Prefix-vs-month bias | +1.98 pp 1500-1999; -1.40 pp 2200+ in full month | analysis doc | executed | prefix was chronological slice | prefix not used for final mix |
| API overlap | 15,187 IDs = 4.83% of accepted month games | analysis doc | executed | exact GameId match | 12,024 games involve API accounts |
| API-excluded eligible pool | 293,228 games | analysis doc | executed | exclude API IDs and API-account games | T 269,744 / V1 24,618 / V2 477 |
| Dump selection hash | `sha256("dump-select-v1-20261120:"+gid)`, first 8 bytes | analysis doc | proposed | whole-month seeded rank | not first N |
| Cap Option A | natural mix: 100k games / 4,842,096 rows / weight 1,841,698.5 | analysis doc | proposed | agent-chosen cap for comparison | split T 91,549 / V1 8,297 / V2 154 |
| Cap Option B | stratified targets 50,000 / 36,293 / 13,707; actual 50,000 / 36,293 / 13,676 = 99,969 games | analysis doc | proposed | agent-chosen allocation; top band pool short by 31 | estimated 4,942,666 rows / weight 2,050,178.2 before build |
| Both-held-out precedence | X_api > V2_both > V1_one > T_train | analysis doc | proposed | strict both-unseen eval kept separate | V2_both 477, never train |
| Prepared-output disk bound | raw 128 MiB; PGN 1.0 GiB; prepared 1.5 GiB; reports 64 MiB; total 2.6875 GiB | analysis doc | proposed | agent-chosen working-set bound | current raw 90.5 MB + meta 90.1 MB; prepared 490.4 MiB |
| P1 build rows | 99,887 games / 4,964,230 rows: train 77,676 / 3,866,847; val 13,549 / 680,951; V1 8,540 / 410,311; V2 122 / 6,121 | build_report / verification | executed | Option B selection; 82 zero-ply games write no rows | frozen drop 24,627 train rows / 24,054 games |
| P1 held-out measurement | 9,103 mover accounts; 453 held out (5.0%); V1 8,540 games; V2 122 games | account_holdout.json | executed | union rule, 5% bucket | train/validation contain 0 held-out players |

## Scheduler, optimizer, diagnostics

| Name (unit) | Old -> current/proposed | Location / precedence | Status | Evidence / classification | Source / impact |
|---|---|---|---|---|---|
| Epochs | 1 | `run_iter1.py` override | executed | user instruction | one epoch per iteration |
| Adaptation LR | 3e-4 | `run_iter1.py` override | executed | 3-point LR check 1e-4/3e-4/1e-3; 3e-4 is the only negative post-warmup slope | 600 steps each, no NaN; 1e-3 plateaus, 1e-4 too slow |
| Scheduler | constant LR + 250-step LinearLR warmup (start_factor 0.001) | `human_run_config.py` | implemented | one-epoch math | per-step scheduler.step() when constant_lr |
| Weight decay / clip / amsgrad | 0.01 / 1.0 / false | inherited config | executed | inherited/agent | smoke + LR check ran clean |
| Optimizer state | reset (fresh AdamW at step 0) | `run_iter1.py` | executed | iter235 checkpoint holds no optimizer state | no migration |
| Smoke bounds | 50 steps / batch 256 / 12,800 rows / cuda:0 / no save | `/tmp/opencode/smoke.py` | executed | 8.81 steps/s, 113 ms/step, no tripwire | disposable, seeded P1 rows |
| Diagnostics windows | early/middle/late at 1/234/469 | `diagnostics_orchestrator.py` owner | stub | concurrent owner; not wired | no live telemetry |
| Probe/sample sizes | 2,000 rows; 5,000 ms budget | diagnostics scripts | implemented/partial | agent/infra | no live claims |

## Human-only training run (Phase B, iteration 1) — 2026-11-21

Status: shard data path built, verified, smoke-tested, and LR-checked; the
three-iteration run is launched. The earlier in-RAM runs were killed by the OOM
killer (31.6 GB peak) and then by a server restart. The pool is now a uint8
memmap sliding window.

| Name (unit) | Value | Location / precedence | Status | Evidence / classification | Source / impact |
|---|---|---|---|---|---|
| Encoding version | 1 | `encoding.py` `ENCODING_VERSION` | implemented | K promotion distinct from Q (planes 56-58) | checkpoint tag rejects mismatch |
| Model / params | b8c128; 2,748,385 = 2,743,821 trainable + 4,564 BN buffers | `beta_chess/model.py` | executed | param reconcile from iter235 state_dict | trainable matches preflight |
| Pool capacity | memory-based sliding window, NOT param count | `human_shards.py`, `memory_guard.py` | executed | 3,866,847 rows = 3.96 GB uint8 on disk; peak RSS 1.55-1.90 GB | memmap, never full corpus in RAM |
| Fresh admission / eviction | append new months at iteration boundary; rotate shard dirs when the window exceeds the memory budget | register | proposed | memory-bound capacity rule | P3 full scale needs shard rotation |
| Per-position bytes (stored) | 1,024 (uint8 states) + ~87 legal CSR + ~17 scalars | measured | executed | 3,866,847 rows = 3.96 GB on disk | 4x smaller than float32, 35x smaller than bit-packed optional |
| Preflight memory fraction | 0.80 of MemAvailable | `human_run_config.py`, `memory_guard.py` | executed | agent-chosen; no approval | estimate 0.417 GB vs 17.76 GB limit, passed |
| Watchdog floor | 2.0 GB MemAvailable | `human_run_config.py`, `memory_guard.py` | executed | agent-chosen; no approval | checked every 10 steps; never breached |
| DataLoader workers / start method | 2 / spawn | `human_run_config.py` | implemented | explicit; workers share memmap, no pickled dataset copy | — |
| Disk floor | 50 GB free on `/dev/sdd` | `run_iter_chunks.py` | executed | agent-chosen; no approval | 927 GB free at launch |
| Warmup | 250 steps LinearLR, start_factor 0.001, then constant | `human_run_config.py` | implemented | agent-chosen; no approval | one-epoch step-based |
| Batch size / accumulation | 256 / 1 | `run_iter1.py` | executed | inherited config | — |
| Shuffle seed | 235 | `human_run_config.py` | implemented | seeded RandomSampler (index-only, no data copy) | resume reproducible |
| P1 shard cache identity | 3,866,847 rows; states sha256 `504bf70ce297015891779b57e082a9f8aea91d4767776e41854b2419af718045`; manifest sha256 `feb318d2af1753a90bda67cb03ce46c76785d0c77a104618ecbc8405b7abf929` | `train_shards_u8/_COMPLETE.json` | executed | 2000-row byte-exact verify vs source; 0 illegal; 0 all-zero | hash-pinned cache, fail-closed |
| 50-step smoke (shard path) | batch 256, 12,800 rows, cuda:0, no save | `smoke_shard.py` | executed | 6.35 steps/s, 157.5 ms/step, peak RSS 1.55 GB, swap 0 | no tripwire |
| LR sweep (shard path) | 1e-4 / 3e-4 / 1e-3, 600 steps each | `lr_check_shard.py` | executed | slopes -2.47e-5 / -2.91e-4 / -1.06e-4; finals 0.9169 / 0.8430 / 0.8277 | 3e-4 keeps fastest decrease |
| Chosen adaptation LR | 3e-4 constant after 250-step warmup | `run_iter_chunks.py` | executed | 13.9 steps/s in LR check | inherited from both sweeps |
| Iteration batch plan | 3 iterations, 1 epoch each, ~12,851 steps | `run_iter_chunks.py` | executed | ~15.4 min/iteration at 13.9 steps/s | no promotion |
| Intra-iteration checkpoint | every 500 optimizer steps, atomic + rotate keep 3 | `human_run_config.py`, `checkpoint.py` | implemented | crash-resume restores batches_consumed/optimizer_steps/RNG/global_step | sampler position via skip-ahead |
| Grad-norm tripwire | rolling median of finite norms (last 100) x 50.0 after 50 samples; non-finite norm is non-fatal (GradScaler skip), fatal only after 20 consecutive | human_run_config.py | executed | early-step statistics rule (fix 4) plus AMP-overflow rule | iter1 aborted at step 5,170 on inf (factor 10); iter3 aborted at step 8,100 on finite 7.6055 vs median 0.6969 = 10.9x (factor 10); factor raised to 50 because grad_clip_norm=1.0 already bounds the update and 38/60 audit iterations show non-finite norms |
| lambda_h | 0.035 folded into value_weight | `beta_chess/human_loader.py` | implemented | λ-scaling test: doubling λ doubles value loss (ratio 2.0) | value_weight = reliability × λ |
| Forbidden sources | book, solved, oracle | `human_run_config.py` | implemented | tripwire raises on presence | source allowlist ('human',) only |
| P3 months | 2025-11..2026-10 (12 months) | `monthly/` | executed | zstd full-stream integrity; 2026-10 hash = pin | 2025-11/2025-12 re-downloaded with fixes |
| Iteration 1 (human-only) | 12,840 steps, wall 549.0 s | `diagnostics/human_only_run/iteration_1.json` | executed | train 0.4678, val 0.7567, 6,171 samples/s, peak VRAM 259.9 MB | ckpt sha256 `2c3ce6e3951876cda6d22e59029c5952c845372c4f4af6a1b8d26ff24692b932` |
| Iteration 2 (human-only) | 12,840 steps, wall 702.4 s | `iteration_2.json` | executed | train 0.7563, val 0.7348, 4,772.8 samples/s | ckpt sha256 `79b18641714b8731`... |
| Iteration 3 (human-only) | 12,840 steps, wall 456.3 s | `iteration_3.json` | executed | train 0.2669, val 0.7225, 7,474.7 samples/s, grad_norm_max 2.71, 1 non-finite norm | ckpt sha256 `cd47a2ba415bf71cc680f98fcf963babc48d7902b889684175021e45ae7b0597` |
| Three-iteration outcome | validation 0.7567 -> 0.7348 -> 0.7225 | `run_summary.json` | executed | all three checkpoints tagged `encoding_version` 1, 2,748,385 params, 11,053,775 B | isolated run root; no promotion |

## Item-5 numerical safety + long-run proposal — 2026-11-21

| Name (unit) | Value | Location / precedence | Status | Evidence / classification | Source / impact |
|---|---|---|---|---|---|
| Policy head output | log_softmax (log-probs), fp32 | `beta_chess/model.py` `OutBlock.forward` | executed | step-5,170 inf was CE gradient -1/p unbounded for a near-zero-prob target (king promo p ~1e-15); the 1e-8 clamp under-reported CE (18.42 vs true 34.54) | bounded softmax-onehot gradient (max abs 1.0), exact CE, no clamp |
| Sparse policy CE | gather log-probs directly, no clamp/log | `beta_chess/loss.py` `sparse_policy_ce` | executed | CE = -Σ π lp(a); gradient bounded | value head stays softmax (wdl_to_q); moves_left stays sigmoid |
| Legal partition | log(Σ_legal exp(lp)) = log(Σ_legal p) | `beta_chess/loss.py` `_legal_log_partition` | executed | log_softmax outputs <=0 so exp() cannot overflow | native search unaffected (own forward) |
| legal_mass_lambda | 0.0 (off) default; 0.1 recommended; 1.0 optional | `loss.py` + `human_run_config.py` | executed (sweep), 0.1 proposed default | aux -log(Σ_legal p) term restores illegal-mass pressure; masked CE stays ~flat | sweep from iter3 on full validation (680,951 rows): λ=0.0 legal mass 0.7530 / masked CE 1.0714 / plain CE 1.4543; λ=0.1 0.9765 / 1.0736 / 1.0998; λ=1.0 0.9957 / 1.0755 / 1.0800. `reports/lambda_sweep.json`; do not set default until user chooses |
| Continuous optimizer (long run) | one AdamW lr 3e-4 (A) vs cosine 3e-4->1e-5 (B); 250-step warmup ONCE | `docs/HUMAN_ONLY_LONG_RUN_PROPOSAL.md` | proposed | replaces fresh-AdamW-per-iteration | recommend (A) constant, switch to (B) on plateau |
| Optimizer state in checkpoints | persist optimizer_state_dict + scheduler_state_dict + global_step + iteration + rng_state | `checkpoint.py` (extend) | proposed | iter checkpoints today hold model_state_dict+model_config only | ~22 MB extra per checkpoint (AdamW moments) |
| Per-game exposure cap | 2 passes per game across the run | proposal | proposed | currently 3 passes; ~30% rows repeat a board (start pos 2.0%) | needs game_id ledger + deterministic skip |
| P3 preparation | 12 months 2025-11..2026-10, P1 admission+dedupe, per-month row budget | proposal | proposed | months already downloaded + zstd-verified | preparation only, no training |
| Human-vs-bot exclusion flag | default OFF; ON for new months | `p1_select.py` `--exclude-human-vs-bot` | proposed | D14 approved; excludes whole human-vs-bot game before per-band cap; writes `excluded_human_vs_bot.json` | P1 default stays 99,969 -> 99,887 -> 4,964,230 |
| P3 build 2025-11 | train-only; hvb flag ON; P1/API dedupe; held-out after cap | `build_monthly_p1.py --month 2025-11` + `postfilter_monthly_p1.py` + `human_shard_builder.py` | executed (1 of 12 months) | first D14 month; frozen drop 0.600% vs P1 0.494% | 90,893 games / 4,514,965 rows / 5,107,122,124 B shards; 17m55s; integrity PASS |

## Decision-only policy reporting — 2026-11-21

Definition fixed by task, not tunable: `legal_count` from the stored legal
mask; forced means `legal_count <= 1`; top-k only counts rows with
`legal_count > k`. Legal buckets are `2`, `3-4`, `5-8`, `9+`.

| Name (unit) | Value | Location / precedence | Status | Evidence / classification | Source / impact |
|---|---|---|---|---|---|
| Very-common position threshold | >20 rows per `raw_board_key` in the split | `eval_accuracy.py` `COMMON_REPEATS` | proposed | agent-chosen stratum; repeat shares measured 18.38% at >20 | separates memorised openings |
| Bootstrap resamples | 500 | `eval_accuracy.py` `N_BOOT` | proposed | agent-chosen; game-cluster percentile CI | runtime bound |
| Bootstrap CI level | 95% | `eval_accuracy.py` `CI` | proposed | agent-chosen | two-sided percentile |
| Bootstrap macro unit | unique `raw_board_key` | `eval_accuracy.py` | proposed | per-position first, then mean | complements per-game micro |

## Navigation cleanup — 2026-11-22

| Name (unit) | Value | Location / precedence | Status | Evidence / classification | Source / impact |
|---|---|---|---|---|---|
| D-NAV1 merge criterion: LOC | <=120 lines | `docs/AGENT_STATE.md` D-NAV1 | proposed | agent-chosen navigation threshold; Step 2 scans tracked `.py` | no merges executed; 0 candidates |
| D-NAV1 merge criterion: importers | exactly 1 module | same | proposed | candidate target is that single importer | conservative; 0 candidates |
| File-listing token estimate | ~12 tokens per file | `.ignore` simulation | proposed, unverified | heuristic only; not measured | estimated 414,300 tokens saved per full listing |

## Unsupported / unknown history

- Per-game cap 120, 85/15 split, 0.80/0.20 fresh/replay, `lambda_h` values,
  `lambda_o` defined by loss share (~half value loss), 10% oracle quota with 5-repeat cap, 3e-4 LR, 8-batch smoke: these are
  **agent-origin proposals**, not user-approved values. They remain pending.
- The prior `<60 s` initial-clock filter is **superseded** by the Lichess
  estimated-duration rule. Its rejection counts are historical, not current.
- The prior 9,296-row king-promotion exclusion is **superseded** by the
  distinct K/Q action mapping; rebuild derived data from raw/v2 inputs.
- `bounded_inputs_v2`, `READINESS_V3`, and the v3 manifests record the current
  effective values. Old v1/v2 files are preserved as history.
- Unknown provenance is marked unknown; no approval is inferred from silence.

## Phase 2 approvals + Phase 3 audit — 2026-11-22

Status: user wrote explicit approval for D1-D15 as listed below. This
**supersedes** the earlier "legal_mass_lambda 0.1 proposed default" row and the
"per-game exposure cap" proposal row. No code was implemented in Phase 3.

| ID | Approved value | Status |
|---|---|---|
| D1 | legal_mass_lambda 1.0 (reports/lambda_sweep.json: mass 0.99572, masked CE 1.07550) | approved |
| D2 | train_fraction 1.0; no early stop/EMA/best-val; save last; validation 680,951 rows held out, not merged; test steps = ceil(rows/256) | approved |
| D3 | 20,000 seeded validation decision rows every 5,000 steps; log-only; abort only on NaN loss or probe CE > step-0 twice consecutively after step 5,000 | approved |
| D4 | finite-only grad mean/max + separate non-finite count (`trainer.py:1410,1430-1438`); test only | approved |
| D5a | CUDA RNG restore already in `0f3543d`; regression test | approved |
| D5b | sampler position restore | deferred |
| D5c | optimizer + GradScaler + scheduler + sampler position in a sidecar file; model checkpoint format unchanged | approved |
| D6 | memmap all train shards, uniform without replacement, seed = base + pass, 2 passes, no board-key cap | amended, approved |
| D7 | LR 3e-4 constant after one 250-step warmup, AdamW wd 0.01, clip 1.0, batch 256, AMP | approved |
| D8 | steps = floor(2*pool_rows/256/1000)*1000 (P1: 30,000) | amended, approved |
| D9 | keep SPRT H0=0, H1=8 Elo, alpha=beta=0.05; add LLR with stated H1, Wilson CI over opening pairs, independence note | approved |
| D10 | fix only the 4 `test_models` log-prob assertions | approved |
| D11 | delete 7 root scripts only after committing them and a 2,000-game rebuild comparison | deferred |
| D12 | tier choice after audit (recommendation below: C) | proposed |
| D13 | `zstd -t` or python zstandard streaming + HTTP Content-Length == size + own sha256 | approved |
| D14 | reuse P1 selector; new months add a flag excluding human-vs-bot games from the human pool into a separate manifest | amended, approved |
| D15 | guard test: human checkpoint names never in production `model_data/`; outputs stay in `diagnostics/human_only_run/model_data/` | approved |

Phase 3 measurements (read-only, executed 2026-11-22):

| Name (unit) | Value | Location / evidence | Status |
|---|---|---|---|
| Raw P3 dumps | 12/12 PASS; 1,020,194,138 B; 4,737,037 `[Event` blocks, 4,737,025 games with movetext (12 zero-move) | `diagnostics/logs/p3_verify_existing2.log`, `p3_verify_existing.log`, `p3_head_sizes.log` | executed |
| D13 size check | local size == HTTP Content-Length for all 12; own sha256 recorded | same logs | executed |
| Bot-mover rows | 0 in all splits; 771 human-vs-bot games / 20,693 human-mover rows (train 2,725, val 515, acct 17,453, both 0) | `p3_bot_checks.log` / `.json` | executed |
| Bot accounts | 9: CatNail 630 g, anti-bot 99, RaspFish 16, NilatacBot 10, StockfishLowDepth 10, Bottios 2, Harakternyk 2, antikairos 1, colinbot 1 | `p3_bot_checks.log` | executed |
| Held-out bot-game accounts | NehaBetea 598 g / 16,840 r; Sweetfighter1 26 g / 613 r (= 624 / 17,453) | `p3_bot_checks.log` | executed |
| Average-rating leak | 69/771 hvb games have human mover <1500 (8.95%, min 1192) | `p3_bot_checks.json` | executed |
| Game masking | shards store no game_id; JSONL stores `game_id` and row order matches shard order | `beta_chess/human_shards.py` | executed |
| Existing shard integrity | 4,964,230 rows; 0 duplicate legal indices, 0 zero-legal rows | direct recheck 2026-11-22 | executed |
| New-month selection | 11 months x 100,000 selected; 1,006,201 train games; 50,006,528 rows pre-frozen | `diagnostics/logs/p3_dryrun_all.json` | executed |
| New-month caps | reuse 50,000 / 36,293 / 13,707 per month, applied after human-vs-bot exclusion; all three bind every new month | same | proposed |
| Cross-month duplicates | 0 of 1,199,891 selected gids | `p3_dryrun_all.log` | executed |
| Frozen-key drop | 0.494% of rows estimated from P1 exact 24,627 / 4,988,857 | `verification.json` | unverified estimate |
| Tier C rows / steps | 53,873,375 pre-frozen; 53,626,343 estimated; 420,000 / 418,000 steps; 4.84 / 4.82 h | audit calculation | proposed |
| Tier C disk | 60.9 GB shards + ~4.9 GB JSONL; host free 95.1 GB -> ~29 GB margin; `/dev/sdd` 922G free | `df -B1 / /mnt/c` | proposed |
| Download months | NONE needed; expected 0 GB | audit | executed (plan only) |
| P1 human-vs-bot rows | 126 train games / 2,725 rows (0.07%) retained; removal would need approval | `p3_bot_checks.log` | open |

## T1 lazy memmap pool + memory guard — 2026-11-22

Status: loader/loop code implemented and tested; no training run. Guard numbers
below are **proposed** unless marked approved. Defaults live in
`beta_chess/human_run_config.py`, `beta_chess/memory_guard.py`,
`beta_chess/trainer.py`; tests in `tests/test_human_pipeline.py`.

| Name (unit) | Value | Location / evidence | Status |
|---|---|---|---|
| Lazy pool state mode | memmap; states excluded from anonymous peak, counted as reclaimable page cache | `memory_guard.py:estimate_pool_peak_gb` | proposed |
| Loader copies | 1 for D2 train-only; 2 for legacy train+val | `human_run_config.py:preflight_loader_copies` | proposed |
| Preflight fraction | 0.80 of MemAvailable | `human_run_config.py:preflight_mem_fraction` | proposed |
| Preflight hard floor | 2.0 GiB above resident legal+weights+metadata | `human_run_config.py:preflight_hard_floor_gb` | proposed |
| Guard byte source | manifest `states_bytes`; actual file sizes for legal CSR, weights, metadata | `memory_guard.py:pool_byte_sums` | executed |
| Model params | 2,743,821 (existing default retained) | `memory_guard.py:estimate_peak_gb` | proposed |
| Passes | 2 passes; block-shuffled chunks under Full run 1 (D6 exact-uniform amended 2026-11-24) | D6 / `data_loader.py:BlockShuffleSampler` | approved |
| Train fraction | 1.0, no validation loader | D2 / `trainer.py` lazy branch | approved |
| Probe rows | 20,000 seeded decision rows | D3 / `trainer.py:build_probe_indices` | approved |
| Probe cadence | every 5,000 steps, log-only | D3 / `trainer.py` | approved |
| Probe seed | 235 | `human_run_config.py:probe_seed` | proposed |
| Probe batch size | 256 | `human_run_config.py:probe_batch_size` | proposed |
| Probe abort | only NaN loss or probe CE > step-0 twice consecutively after step 5,000 | D3 / `trainer.py:ProbeTracker` | approved |
| Throughput warning | log when rolling 100-step optimizer rate < 60% of the first 1,000-step median rate; at most once per 1,000 steps; no abort | `trainer.py` Step D | approved |
| GPU snapshot cadence | every 5,000 optimizer steps, one `nvidia-smi` util/SM clock/mem clock/temp/power line; log-only | `trainer.py` Step D | approved |
| Pilot max steps | 0 in code (uncapped); 70,000 used for pilot A/B (D8) | `human_run_config.py:max_steps` | executed |
| Top-account row weight | x2.0 mover rows, normal opponent rows, applied lazily; pilot A x1.0 vs B x2.0 | `human_run_config.py`, `human_shards.py` | executed |
| Top-account exclusion mode | new builds exclude API gids only; drop the "either of 50 accounts" clause; legacy behavior remains default behind a flag | T3 design, not implemented | proposed |
| Top-account stratum | separate stratum outside the regular band caps; same 120-ply cap | T3 design, not implemented | proposed |
| Top-account weight storage | build-time sidecar row mask/multiplier plus manifest entries; no shard format change and no new source id | T3 design, not implemented | proposed |
| Top-account set | 50 IDs from `raw/acquisition_meta.json`; 10-16 active per month; 12-month 105,597 games / 5,255,287 rows | `diagnostics/logs/t3_top_accounts.json` | executed |

## T3 top stratum build + pilot pools — 2026-11-22 (build approved)

Approved scope: top stratum for 2025-11 and 2026-10 only, API-gid eval-only
shards if missing, regular pool for the other 10 months NOT built. Single
writer, no training, no downloads, no push.

| Name (unit) | Value | Location / evidence | Status |
|---|---|---|---|
| Top stratum months | 2025-11 + 2026-10 only | user approval 2026-11-22 | approved |
| Top stratum selection | admitted; API gid removed; held-out bucket removed; human-vs-bot removed; >=1 of 50 top accounts | `tools/human_preflight/monthly/build_top_stratum.py` | approved |
| Top stratum band caps | none (outside the 50,000/36,293/13,707 caps) | same builder | approved |
| Top stratum rows | 120 human plies/game cap; both movers kept | same builder | approved |
| Frozen-row postfilter | same `frozen_keys()` set as the regular pool, applied before shards | `postfilter_monthly_p1.py` | approved |
| Top-mover mask | uint8 per row, 1 = mover is a top account; `top_mover_mask.u8` + `.json` beside shards | builder `--mask-only` | approved |
| Top-mover loss multiplier | config `HumanRunConfig.top_mover_multiplier`, applied lazily to policy weight at load; shards unchanged; pilot A x1.0, pilot B x2.0; outcome TIE, keep x1.0 | `human_run_config.py`, `human_shards.py` | executed |
| API-gid eval shards | eval-only, marker `EVAL_ONLY.json`; trainer pool refuses them; eval loaders pass `allow_eval_only=True` | `human_shards.py` + test | approved (guard) |
| Regular pool other months | legacy account exclusion kept; disjoint from top stratum; NOT built | user approval 2026-11-22 | approved |
| Pilot pool rows (post-postfilter) | P1 3,866,847 + 2025-11 4,514,965 + top stratum 664,625 = 9,046,437 | built manifests | executed |
| Pilot pool rows (pre-postfilter) | 9,052,259 (top stratum 670,447 before frozen-row drop of 5,822) | T3 counts + build report | executed |
| Pilot steps | floor(2*9,046,437/256/1000)*1000 = 70,000 | D8 formula; run in pilot A/B | executed |

## T3 top stratum v2 — 2026-11-23 (casefold fix, approved)

| Name (unit) | Value | Location / evidence | Status |
|---|---|---|---|
| Account matching | `casefold()`; `--legacy-exact-accounts` reproduces old builds | `account_norm.py`, `build_top_stratum.py` | approved |
| Regular-pool dedupe | exclude every gid in P1 2026-10 and 2025-11 `selection.json` | `--exclude-gids-from` | approved |
| Frozen-eval rows | drop `frozen_eval_keys()` input keys before shards | `--drop-frozen-eval` | approved |
| Top v2 games | 29,149 before regular-pool dedupe -> 18,361 after (18,329 distinct) | `prepared/top_stratum_v2_2025-11_2026-10_casefold/build_report.json` | executed |
| Top v2 rows | 890,074 rows; 474,463 top-mover rows | shard manifest + mask | executed |
| Top v2 mask sidecars | pool root and `train_shards_u8/` | `top_mover_mask.u8` + `.json` | executed |
| Regular-pool mask sidecars | P1 3,866,847 rows (83,824 top); 2025-11 4,514,965 rows (192,729 top) | `train_shards_u8/top_mover_mask.u8` | executed |
| API eval mask sidecar | 1,154,254 rows; 699,231 top-mover rows | `api_gid_eval_shards_u8/top_mover_mask.u8` | executed |
| Integrity | 0 duplicate legal indices; rows == manifest == JSONL == mask; all gid overlaps 0; 0 held-out rows; 0 bot rows | `diagnostics/logs/top_v2_integrity.log` | PASS |
| Superseded artifact | old top stratum `top_stratum_2025-11_2026-10` | `SUPERSEDED.json` (not deleted) | superseded |

## Pilot A/B pre-registered decision rule — 2026-11-22

Registered before any pilot A/B checkpoint exists. Pilot A uses
`top_mover_multiplier=1.0`; pilot B uses `2.0`; both use iter235 as base, the
same seed and sampler, 70,000 steps, and the three training shard dirs.

| Name (unit) | Value | Location / evidence | Status |
|---|---|---|---|
| Primary metric | decision-only policy CE (`legal_count > 1`) on top-mover rows of the API-gid eval set | `docs/PILOT_EVAL_PROPOSAL.md` | executed |
| Guard metric | validation decision-only policy CE; B must not regress by more than 0.01 versus A | same | executed |
| B checkpoint spread | max minus min of B's decision-only primary CE at steps 60,000 / 65,000 / 70,000 | rule below | executed |
| Decision | B wins only if `CE_B < CE_A - spread_B` on the primary metric and the guard holds; otherwise TIE and choose x1.0 | rule below | executed |
| Tie outcome | keep `top_mover_multiplier=1.0`; do not declare a winner beyond this rule | rule below | executed |

Executed results (`diagnostics/logs/pilot_eval_full.json`,
`pilot_eval_B_milestones.json`):

| Name (unit) | Value | Status |
|---|---|---|
| Primary CE, pilot A | 1.559690 | executed |
| Primary CE, pilot B | 1.559653 (gain 0.000037) | executed |
| B spread, 60k/65k/70k | 0.016765 | executed |
| Win threshold `CE_A - spread_B` | 1.542925 | executed |
| Guard, validation CE A -> B | 1.504742 -> 1.507039 (+0.002298, limit +0.010000) | executed |
| Rule result | TIE; keep x1.0 | executed |

## Phase IV capped parse optimization — 2026-11-22

Registered caps from the user approval: 120 min agent wall clock total, every
command under `timeout 900`, profiling and tests only, no full-month builds, no
downloads, no deletions, and no weight/shard changes. Status values below are
measurement outcomes, not production changes.

| Name (unit) | Value | Location / evidence | Status |
|---|---|---|---|
| Profile slice | first 20,000 game blocks of 2025-11 | `diagnostics/p4_profile.py` | executed |
| 20k baseline parse | 91.901 s (tokenize all 51.368 + replay 40.533) | `phase4_profile_20000.log` | executed |
| 20k header-first estimate | 56.181 s, 1.64x | same | executed |
| 5k exactness subset | 2025-11 first 5,000 blocks; 1,541 selected, 1,538 games, 75,511 rows | `phase4_exact_2025-11.json` | executed |
| 5k wall time | 62.139 s -> 37.417 s, 1.661x | same | executed |
| 5k output equality | four gzip files byte-identical SHA-256 | same | executed |
| P1 2026-10 selection | 99,969; gid hash `433092b1428908d11622894037e16ba4431091c2c5a8b9c3f10a35b29172d90a` | `phase4_select_2026-10.json` | executed |
| P1 2025-11 selection | 90,975; gid hash `12b725dbce6fcb3e31c2bc92ea55a64ac3c3f7a3e65f112270a6aebc9b7eec63` | `phase4_select_2025-11.json` | executed |
| Full P1 rebuild | not run; 99,887 games / 4,964,230 rows remain the build-report reference | `monthly_p1_2026-10_optionB/build_report.json` | deferred by cap |
| Estimated 2025-11 build | 26m28s -> 15m56s | extrapolation from 1.661x | proposed |
| Estimated build + shards | 44m23s -> 33m51s, about 1.31x | same, shard step unchanged | proposed |
| Stop-loss | gain below 2x; keep current parser | user Phase IV rule | executed |
| Shared header route | 20k blocks in 0.806 s: P1 5,577; top 644 (642 expected, 2 rowless extras); API gid 0 | `phase4_route_2025-11.json` | executed |
| Native replay | none found; python-chess remains the replay path | `cProfile` top costs | executed |

## Full run 1 — 2026-11-23 (approved, launched)

| Name (unit) | Value | Location / evidence | Status |
|---|---|---|---|
| Pool rows | 26,417,420 = 3,866,847 P1 2026-10 + 4,514,965 2025-11 + 13,146,506 new regular 07/08/09 + 890,074 old top v2 + 3,999,028 new top v2 07/08/09 | full-run dry run log | executed |
| Optimizer steps | 206,000 = floor(2 * 26,417,420 / 256 / 1000) * 1000; sanity band 150,000-250,000 | `diagnostics/full_run1_driver.py` | executed |
| Base | iter235, SHA-256 verified before launch | `model_data/current_net_b8c128_iter235.pth.tar` | executed |
| Passes / order | 2 passes; per pass shuffle 512-row chunk order with seed = base + pass, shuffle rows inside each chunk; each row exactly once per pass. Deviates from D6 exact-uniform order; approved 2026-11-24 | `data_loader.py:BlockShuffleSampler` | approved |
| Chunk size | 512 contiguous rows; matching states, legal CSR, and row_ptr loaded together, zero-based, released after use | `data_loader.py:BoardData._chunk_for`, `human_shards.py:chunk_spans` | approved |
| Chunk buffer | 512 chunks shuffled per buffer (~262,144 rows); at most 64 cached chunks per shard directory | `BlockShuffleSampler`, `BoardData._chunk_cache_limit` | approved |
| Chunk I/O | exact `os.pread` of each 512-row chunk with `POSIX_FADV_RANDOM`; no mmap fault path, so kernel `read_ahead_kb=8192` cannot over-read | `data_loader.py:_pread_source`, `BoardData._chunk_for` | approved 2026-11-24 |
| Optimizer | AdamW wd 0.01, LR 3e-4 constant after one 250-step warmup, clip 1.0, batch 256, AMP | driver + trainer | approved |
| Milestones | every 10,000 steps, all kept; final `full1_iter1.pth.tar` + resume sidecar | trainer | executed |
| Live abort floors | MemAvailable < 4 GB or `/mnt/c` free < 25 GB | sampler + batch scripts | approved |
| Loader order (superseded D6 order) | block-shuffle: 512-row contiguous chunks, 512-chunk shuffle buffer, chunk order seed = base + pass, rows shuffled inside each chunk | `data_loader.py:BlockShuffleSampler`; deviation registered 2026-11-24 | approved |
| Chunk read path | exact 512-row `pread` of states and legal CSR with `POSIX_FADV_RANDOM`; no kernel read-ahead | `data_loader.py:_chunk_for` | approved |
| Resume batch skip | lazy-pool restart uses `_resumed_batches_consumed=0`; optimizer step retains checkpoint value | `trainer.py` crash-resume block | approved |
| Speed gate (withdrawn) | abort if rolling steps/s < 15 over first 2,000 resumed steps; withdrawn 2026-11-24 before restart10 | `diagnostics/full_run1_monitor.sh` | superseded |
| Speed gate result (withdrawn gate) | aborted at step 24,020, 11.23 steps/s, 2026-11-24T02:34:44+08:00 | `full_run1_restart9_monitor.log` | executed |
| Speed gate (restart10, proposed) | abort only if rolling rate < 8 steps/s over steps 28,000-32,000; first 4,000 steps after resume are warm-up; 15 steps/s gate withdrawn | `full_run1_monitor.sh` | executed, not triggered |
| Restart10 monitoring | steps/s every 1,000; nvidia-smi util/clocks, top-3 CPU processes, major faults/s, MemAvailable every 5,000 | `full_run1_monitor.sh` | executed |
| Full run 1 completion | 206,000 steps; 2026-11-24T05:07:59 -> 07:55:40 +08:00; 2 h 47 m 41 s; 18.09 steps/s average; final sha256 `ed1655a6...918d6` | `full_run1_restart10.log` | executed |
| Full run 1 eval | inference only on 5 frozen sets; best decision CE on all sets; pilot A still best king top-1 | `docs/FULL_RUN1_REPORT.md`, `diagnostics/logs/full_run1_eval.json` | executed |

## Header-first default — 2026-11-23 (Step E, approved)

The Phase IV stop-loss (keep the full parser) is superseded by the user's Step
E approval: header-first is now the default for new monthly builds.

| Name (unit) | Value | Location / evidence | Status |
|---|---|---|---|
| Monthly P1 parser default | header-first: header gid decides selection; movetext parsed only for selected games | `build_monthly_p1.py:iter_selected_games` | approved |
| Legacy parser switch | `--legacy-parser` restores full `chess.pgn` parse of every block | same CLI | approved |
| Monthly API account mode | `casefold()` by default; `--legacy-exact-accounts` keeps historical exact case | `build_monthly_p1.py` | approved |
| Exactness gate account mode | run with `--legacy-exact-accounts` so registered counts/hashes reproduce | `diagnostics/p4_header_first.py` | executed |
| 2026-10 selection gate | 99,969; `433092b1428908d11622894037e16ba4431091c2c5a8b9c3f10a35b29172d90a` | `diagnostics/logs/p4_guard_2026-10.log` | PASS |
| 2025-11 selection gate | 90,975; `12b725dbce6fcb3e31c2bc92ea55a64ac3c3f7a3e65f112270a6aebc9b7eec63` | `diagnostics/logs/p4_guard_2025-11.log` | PASS |
| 5k parser exactness | 2026-10 byte-identical, 1.69x; 2025-11 byte-identical, 1.39x | `p4_exact_legacy_2026-10.log`, `p4_exact_legacy_2025-11.log` | PASS |
| Per-month guard | first 20,000 blocks; legacy full-parse selector vs header-first selector; both casefold; gid sets identical | `p4_guard_{2026-10,2025-11}.log` | PASS |
| Guard 2026-10 | 13,849 selected; `3655698860e92daf6811077ad2c9f491cdd9113cebf9382adca11a2ac7bcf080`; 0 missing/extra | same | executed |
| Guard 2025-11 | 13,089 selected; `f4909e4ed89841b35aab393a6a224dfe0491ea43ec98865442c25bfa91100437`; 0 missing/extra | same | executed |
| New-build output path | pass an absolute `--out`; relative paths fail the report `relative_to(ROOT)` check after JSONL write | `build_monthly_p1.py` batch 2026-09/08/07 | approved |
| Per-month top v2 | header-first, casefold, disjoint from that month's regular pool, same integrity gates, `timeout 3600` each | user approval 2026-11-23 | approved, pending |



## Arena tournament defaults — 2026-11-24 (proposed, not approved)

Used by `evaluation/arena_tournament.py`; every value below is agent-chosen
unless marked inherited. Status is `proposed`: the code exists but the
tournament has not been approved or run.

| Name (unit) | Value | Location / evidence | Status |
|---|---|---|---|
| Opening count | 150 distinct openings per pairing (300 games, both colours) | `evaluation/arena_tournament.py:DEFAULT_OPENINGS` | proposed |
| Opening source | `validation.jsonl.gz` rows with `split=validation` and `ply=9`; `opening_prefix_8` replayed | `sample_validation_openings` | proposed |
| Opening exclusion | reject a line if any position before a move, or the start position, has exactly one legal move | `_line_flags` | proposed |
| Opening dedupe | by replayed FEN, then sorted; seeded draw without replacement | `sample_validation_openings` | proposed |
| Opening seed | 235 | `DEFAULT_SEED` | proposed |
| Reads per move | 400 | `DEFAULT_READS`; matches the earlier arena and is not reduced | inherited |
| Worker processes | 4, one CPU thread each, spawn context | `DEFAULT_WORKERS`, `_worker_init` | proposed |
| Opening temperature | tau 0.5 for the first 8 plies | `TAU`, `TEMP_PLIES` | inherited |
| Bradley-Terry anchor | iter235 = 0 Elo | `ANCHOR` | user-specified |
| Bootstrap | 1000 resamples of opening pairs, stratified within pairing, 2.5/97.5 percentiles | `DEFAULT_BOOTSTRAP`, `bootstrap_elo` | proposed |
| SPRT | H0=0, H1=8 Elo, alpha=beta=0.05, fixed 300-game report | `_sprt_bounds`, `_sprt_summary` | user-specified |

## Full run 2 execution — 2026-11-25 (executed)

| Name (unit) | Value | Location / evidence | Status |
|---|---|---|---|
| Fallback pool | 2025-12 + 2026-01 + 2026-02 = 13,102,897 rows | user-approved fallback; 2026-03 shard job `rc=124` at 2026-11-25T00:45 | executed |
| Steps | `floor(13,102,897 / 256 / 1000) * 1000` = 51,000 | driver `--steps 51000`; 13,056,000 samples = 99.64% of one pass | executed |
| LR schedule | 3e-4 constant, `warmup_steps=0`, optimizer state from full1 sidecar | user-specified; trainer `LambdaLR(1.0)` path | executed |
| Throughput floor | 8 steps/s over steps 6,000-10,000 | user-specified; trainer `min_steps_per_s`; measured 18.824 steps/s | executed |
| Checkpoint | `model_data/full2_iter1.pth.tar`, sha256 `da5fd38ae0cf29a7e7e598ac4e90f0ed2afae167791a809761b1d18293430270` | run summary | executed |
| Arena post-run anchor | full1 = 0 Elo for the two requested pairings, because iter235 was not in the arena | agent-chosen for this report only; pair Elo also reported | proposed |
| Restricted Elo filter | `king_promotion_available == false` for every game | agent-chosen per user request; 368 games | executed |
| Full1 coverage method | replay block-shuffle sampler seed 235 with restart segments 8,500 / 13,500 / 2,000 / 182,000 batches | deterministic reconstruction; no per-row counter exists | executed |
| Full1 coverage buckets | 0: 0; 1: 20.62%; 2: 67.43%; 3+: 11.94% (4+: 6.80%) | `diagnostics/logs/full1_coverage_hist.json` | executed |

## Full run 3 execution — 2026-11-25 (executed)

| Name (unit) | Value | Location / evidence | Status |
|---|---|---|---|
| Pool | 2026-03 regular P1 only = 4,512,421 rows | rebuilt shards; gate `p4_integrity_gates_full3.json` | executed |
| Steps | `floor(4,512,421 / 256 / 1000) * 1000` = 17,000 | driver `--steps 17000`; 4,352,000 samples = 96.44% one pass | executed |
| Base | full2 final + full2 optimizer sidecar | base sha `da5fd38a...430270`; sidecar optimizer_steps 51,000 | executed |
| LR schedule | 3e-4 constant, `warmup_steps=0` | trainer `LambdaLR(1.0)` path | executed |
| Throughput floor | 8 steps/s over steps 6,000-10,000, measured once | user-specified; fixed in `463ac19` after a one-step false abort | executed |
| Checkpoint | `model_data/full3_iter1.pth.tar`, sha256 `40c6034a8ae8e9282641a0509aa3fb3828f22de01ba5d7f8cd02ff36d9e5b585` | run summary | executed |
| Arena post-run anchor | full2 = 0 Elo for full3 pairings, because iter235 was not in the arena | agent-chosen for this report only; pair Elo also reported | proposed |
| Restricted Elo filter | `king_promotion_available == false` for every game | agent-chosen per user request; 324 games | executed |
| Full2 coverage method | 51,000 batches x 256 rows, one pass, no restarts; consumed rows only | deterministic count; no per-row counter | executed |
| Full2 coverage buckets | 0: 0.358%; 1: 99.642%; 2: 0; 3+: 0 | `diagnostics/logs/full2_coverage_hist.json` | executed |

## Full run 4 execution — 2026-11-25 (executed)

| Name (unit) | Value | Location / evidence | Status |
|---|---|---|---|
| Pool | 2026-04 + 2026-05 + 2026-06 regular P1 only = 4,475,474 + 4,518,442 + 4,478,928 = 13,472,844 rows | shards built 2026-11-25; gate `p4_integrity_gates_full4.json` | executed |
| Steps | `floor(13,472,844 / 256 / 1000) * 1000` = 52,000 | driver `--steps 52000`; 13,312,000 samples = 98.81% one pass | executed |
| Base | full3 final + full3 optimizer sidecar | base sha `40c6034a...e5b585`; sidecar optimizer_steps 17,000 | executed |
| LR schedule | 3e-4 constant, `warmup_steps=0` | trainer `LambdaLR(1.0)` path | executed |
| Throughput floor | 8 steps/s over steps 6,000-10,000, measured once | user-specified; measured 16.279 steps/s | executed |
| Checkpoint | `model_data/full4_iter1.pth.tar`, sha256 `f0f958a1bcd0115ffb352750fd7b6f260c096905e993c06edd1e9e9aea502721` | run summary | executed |
| Arena post-run anchor | full3 = 0 Elo for full4 pairings, because iter235 was not in the arena | agent-chosen for this report only; pair Elo also reported | proposed |
| Combine anchor option | `combine_outputs(..., anchor=...)` and CLI `--anchor`; default remains iter235 | added 2026-11-25 so chain runs can anchor at their base model | proposed |
| Restricted Elo filter | `king_promotion_available == false` for every game | agent-chosen per user request; 349 games | executed |
| Full3 coverage method | 17,000 batches x 256 rows, one pass, no restarts; consumed rows only | deterministic count; no per-row counter | executed |
| Full3 coverage buckets | 0: 3.555%; 1: 96.445%; 2: 0; 3+: 0 | `diagnostics/logs/full3_coverage_hist.json` | executed |

## Full run 5 (full5-lite B) — approved 2026-11-25

Approval phrase: `APPROVE TRAIN full5-lite B`. `approved` below means the value
came from that instruction; `proposed` means the agent chose it and records it
here, as required by AGENTS.md A5. Plan doc: `docs/FULL_RUN5_PROPOSAL.md`.

| Name (unit) | Value | Location / evidence | Status |
|---|---|---|---|
| Pool | 9,726,887 top-stratum v2 rows (2025-12..2026-06) + 3,242,296 replay = 12,969,183 | user phrase; month counts verified against `_COMPLETE.json` | approved |
| Replay rows | `ceil(9,726,887 / 3)` = 3,242,296 (25% of total) | user phrase | approved |
| Replay sampling | uniform without replacement over the concatenation of the seven regular P1 pools, seed 235, stored as a runtime index view (no new shard) | user phrase (rows/seed); index-view implementation proposed (no builds allowed) | approved |
| Chunk plan | 512-row chunks; 25,330 full chunks; one seed-235 permutation; first 25,000 chunks = 12,800,000 rows; 330 chunks (168,960 rows) unused | user phrase; `plan_segment_spans` in `beta_chess/mixed_pool.py` | approved |
| Segments | 10 segments x 2,500 chunks | user phrase | approved |
| Steps | 10 x 5,000 = 50,000 optimizer steps, batch 256 | user phrase | approved |
| Segment shuffle/rng seeds | 235 + segment index; plan/replay/probe seed 235 | agent-chosen; recorded in each boundary manifest | proposed |
| LR schedule (option B) | constant 3e-4 to global step 35,000, linear decay to 3e-5 (factor 0.1) at step 50,000, computed from the global step after each optimizer step | user phrase | approved |
| Optimizer/GradScaler | restored from the full4 sidecar (`optimizer_steps` 52,000); no scheduler state | user phrase | approved |
| Probe baseline | full4 20,000-row validation CE = 1.438111121; entry probe must match within 0.003 | recomputed 2026-11-25; tolerance agent-chosen | proposed |
| Probe rows/seed/shard | 20,000 rows, seed 235, `monthly_p1_2026-10_optionB/validation_shards_u8` | same set as full3/full4 probes | approved |
| King probe rows | 3,553 validation rows (top-1, mean p) | same detection as `diagnostics/pilot_eval.py` | approved |
| Throughput floor | 8 steps/s over global steps 6,000-10,000 | user phrase; measured on local steps 1,000-5,000 of segment 1 | approved |
| Probe abort | probe CE above step-0 value on two consecutive boundaries after step 5,000 | user phrase | approved |
| Success gate | validation CE <= 1.420459 OR full5-vs-full4 Elo 95% CI lower bound > 0 over 600 games | user phrase | approved |
| Gate guard | validation CE <= 1.4285 | user phrase | approved |
| Arena protocol | 150-opening default suite run twice with opening seeds 235 and 236, both colours, 600 games; 300 games vs iter236; no-king-available table | user phrase (600/300/no-king); seeds and pooled merge proposed because `combine_outputs` needs identical openings | approved |
| Checkpoints | 10 atomic boundary models + sidecars + sha256 manifests; keep all models; resume from the last verified boundary; supervisor auto-resume <= 2 | user phrase | approved |
| PAUSE flag | `diagnostics/human_only_run/full_run5/PAUSE`, checked at every boundary, exit 0 with status PAUSED | user phrase | approved |
| Entry-probe tolerance | plus/minus 0.003 CE around 1.438111121 | agent-chosen, mirrors full2/full4 drivers | proposed |
| Run outputs | `diagnostics/human_only_run/full_run5/`, prefix `full5_` | user phrase | approved |

### Full run 5 outcome reporting (added 2026-11-25 after the abort)

| Name (unit) | Value | Location / evidence | Status |
|---|---|---|---|
| Evaluation model after abort | terminal trained model `full5_seg02_iter1.pth.tar` (global step 15,000); `full5_seg01` (step 10,000, last verified boundary) reported for the trajectory | abort fired after segment 2 finished its steps, so its model and sidecar were written atomically before the probe | proposed |
| Pooled 600-game merge | pairs keyed by (input file, opening); Elo from the pooled game score rate; 95% CI from `bootstrap_elo` with 1,000 resamples over opening pairs, anchor = baseline model, seed 235 | `tools/full5_arena_pool.py`; `--combine` cannot merge runs with different openings | proposed |
| King-restricted arena tables | restrict game records to `king_promotion_available` true / false, then the same Elo and bootstrap CI | user phrase (no-king table) | approved |
| Report length | `docs/FULL_RUN5_REPORT.md` at most 120 lines | user phrase | approved |

## Play-strength diagnostics and D8 value pilot — 2026-11-26 (proposed, not approved)

| Name (unit) | Value | Location / evidence | Status |
|---|---|---|---|
| D1 sanity games | 100 games/model (50 openings x both colours), MCTS 400 reads, tau 0.5 first 8 plies, then argmax; random legal mover | `diagnostics/play_strength_diag.py` | proposed |
| D2 ablation games | 300 games per pairing, default 150-opening suite, seed 235, reads 100/400/1600, value-zero = q forced to 0 | same script | proposed |
| D3 calibration bins | 5 equal-width p(win) bins; ECE = sum n/N |x|; AUC = win vs rest | `diagnostics/value_policy_audit.py` | proposed |
| D3 bucket edges | ply <=10, 11-30, 31-60, >60; pieces <=6, 7-12, >12; legal 1, 2-3, 4-8, 9-16, 17+; captures 0, 1, 2+ | same script | proposed |
| D3b train sample | 200,000 rows, uniform seed 235, from the 2026-10 train shards | same script | proposed |
| D6 Fairy-Stockfish ladder | fixed nodes 1, 10, 100, 1,000; UCI `UCI_Variant=antichess`; prebuilt linux binary | installed at `tools/third_party/fairy-stockfish_x86-64`; inference only | executed |
| D6 disk cost | 2,337,696 bytes (2.2 MiB) x86-64 ELF, dynamically linked, not stripped; GPLv3 licence | measured | executed |
| D8 pilot steps | 15,000 per arm from full4; batch 256; LR 3e-4 constant | `docs/AGENT_STATE.md` D8 section | proposed |
| D8 value coefficients | V0 0.035; V1 0.3 + per-game weighting; V2 1.0 + per-game weighting + 10% oracle mix | same | proposed |
| D8 pilot wall time | V0 ~20 min; V1 ~22 min; V2 ~25 min; total ~67 min (15,000 steps at 14.98-17.42 steps/s + ~4 min eval) | same | proposed |
| D8 oracle split | by opening line, 20% of lines held out, sha256(235:line) first 64 bits; holdout line `f3d5_new` (316 rows) | `diagnostics/oracle_inventory.py` | proposed |
| D8 gates | value CE better in every phase + overall; oracle holdout accuracy > full4; policy CE regression <= 0.003; D2 MCTS-400-vs-policy Elo CI lower > 0 | same | proposed |
| S1 timing positions | 8 positions at plies 8/10/12/14/16/18/20/22 of one full4 400-read line; one warmup move per read count; CUDA synchronize around each move | `diagnostics/play_timing.py` | executed |
| S1 timing reads | 75, 400, 1600, 6400; single process, `tools.play.engine_move` path | same | executed |
| S3a calibration split | validation games 50/50, seed 235; fit on half, score on the other; LBFGS 200 iters | `diagnostics/value_calibration.py` | executed |
| S3a calibration map | softmax((logits + b)/T), b2 = 0; report uncalibrated, temperature-only, bias-only, temperature+bias; bucket-local fit 100 iters | same | executed |
| S3a calibration buckets | ply <=10, 11-30, 31-60, >60; constant = calibration-half class frequency | same | executed |
| S3b non-win set | all `*_mcts400_vs_random` non-wins in `full5_d1_sanity.json`; artifact has 2 full4 and 2 full5 (user said 3 full4); no third game fabricated | `diagnostics/d1_nonwin_analysis.py` | executed |
| S3b decisive rule | loss: last candidate turn with value-head expected score >= 0.5; draw: largest drop in expected score; also report largest best-Q minus chosen-Q drop | same | executed |
| S3b replay search | full4 MCTS 400 at every candidate turn; value head W/D/L + root/child visits; PGN per game | same | executed |
| S4 ladder openings | 150 validation openings, seed 235, both colours, 300 games per rung | `diagnostics/fairy_ladder.py` | executed |
| S4 ladder rungs | FSF `go nodes` 1/10/100/1000 x full4 MCTS 400/1600; 8 pairings | same | executed |
| S4 ladder game rules | max 120 fullmoves; full4 tau 0.5 first 8 plies then argmax; FSF deterministic at fixed nodes; seed0 3000; 4 workers | same | executed |
| S4 FSF binary | GPLv3, `fairy_sf_14/fairy-stockfish_x86-64`, 2,337,696 bytes, sha256 `ab6b85823152e78654092dc2fbb154956a559c6ef0455d728268544390ee150f`, URL `https://github.com/fairy-stockfish/Fairy-Stockfish/releases/download/fairy_sf_14/fairy-stockfish_x86-64` | `tools/third_party/` | executed |

## SEARCH_FORCED / value readiness — 2026-12-09 (proposed, not approved)

| Name (unit) | Value | Location / evidence | Status |
|---|---|---|---|
| S2 search flags | `forced_chain` false, `mcts_solver` false, `max_forced_chain` 64 | `native_core/src/search.rs`; `config.py` MCTSSettings | proposed, default OFF |
| S3 equivalence | old-vs-new flags off: 20/20 moves, max visit diff 0.000000 | `diagnostics/logs/search_equiv_old_vs_new_off.txt` | executed |
| S4 oracle | C1 300/0, C2 1000/0, C3 200/0, C4a/b 100000/0 | `diagnostics/logs/oracle_c1..c4.txt` | executed |
| S6 one-legal root share | 0.369165 at 400 reads, 0.329241 at 1600 | `diagnostics/logs/search_forced_measure.json` | executed |
| S6 pool one-legal share | 0.306783 of 3,866,847 rows | `diagnostics/logs/search_pool_stats.json` | executed |
| S7 P5 time match | candidate 500 reads vs OFF 400: score 0.543333, Elo +30.2 [-25.4,+85.8] | `diagnostics/logs/search_forced_p5_timematch.json` | executed |
| S8 calibration map | softmax((value logits + b)/T), b=(0.015892,-0.628149), T=0.419203 | `diagnostics/logs/s8_v1_value_calibration.json` | proposed, inference OFF |
| S8 V2 calibration gain | 0.5050 score, +3.5 Elo [-51.9,+58.8] | `diagnostics/logs/s8_v2_calibrated_arena.json` | executed |
| S8 V3 value ablation | q=0 vs normal: 0.123333 score, -340.7 Elo [-424.4,-257.0] | `diagnostics/logs/s8_v3_value_ablation.json` | executed |
| S8 oracle inventory | 3,363 rows, 2,305 exact WDL, holdout line `f3d5_new` 316 rows | `diagnostics/logs/s8_oracle_inventory.json` | executed |
| S8 label throughput | self-play 23,951 labels/h/worker; full4-vs-FSF 169,538/h; FSF depth 8 202.96 pos/s | `diagnostics/logs/s8_v5_bot_feasibility.json` | executed |
| S8 play.py default proposal | `--reads 1600`, flags OFF (flags not proven non-inferior) | `docs/SEARCH_FORCED_REPORT.md` | proposed, not applied |

## VALUE_PILOT_SFV — 2026-12-09 (proposed)

| Name (unit) | Value | Location / evidence | Status |
|---|---|---|---|
| S2a sample | 20,000 validation rows, 5,000 per ply bucket, seed 235, 2,500 per bucket from each 50/50 game half | `diagnostics/sfv_s2_value_labels.py` | proposed |
| S2a FSF label | `Fairy-Stockfish` antichess, depth 8 and 10, one thread, nice 10, persistent UCI; cp / mate ±10000 | same | executed |
| S2a FSF map | logistic `p=sigmoid(a*cp/100+b)` fit on calibration half of games; AUC and BCE scored on held half; target win vs rest (`z>0.5`) | same | executed |
| S2a FSF throughput | 60.62 positions/s (both depths, 40,000 evals in 659.8 s) | `diagnostics/logs/sfv_s2_value_labels.json` | executed |
| S2a FSF use rule | per bucket only if FSF AUC >= full4 AUC + 0.05; result: no bucket qualifies, approved FSF rows = 0 | `diagnostics/logs/sfv_s2_summary.txt` | executed |
| S2b oracle cap | each oracle row <=5 times across the pilot; training-eligible 3,047 rows (3,363 minus 316 held-out) => 15,235 row instances | `diagnostics/logs/sfv_s2_summary.txt` | proposed |
| S2b oracle share | 15,235 / 3,866,847 = 0.394%; all-3,363 upper bound 16,815 / 3,866,847 = 0.435% | same | proposed |
| S2c tablebase | 2-3 piece LCTB 3.57 MB measured; 4+ piece UNKNOWN | `diagnostics/logs/s8_oracle_inventory.json` | executed |

## VALUE_PILOT_SFV S3 pre-registration — 2026-12-09 (proposed)

Status: proposed, NOT approved. No training, arena, pointer change, or promotion.

| Item | Value |
|---|---|
| Base | `model_data/full4_iter1.pth.tar` sha256 `f0f958a1...502721` + sidecar `full4_iter1.pth.tar.resume.pt` sha256 `e375d904...f214be` |
| Steps | 15,000 per pilot, sequential V0, V1, V2, V3; batch 256; AMP on; grad clip 1.0 |
| Optimizer | AdamW sidecar resume; LR 3e-4 constant, no new warmup; policy loss unchanged |
| Value knobs | `legal_mass_lambda` 1.0; same policy data pool in all arms |
| V0 | value weight 0.035 (current), no per-game weighting |
| V1 | value weight 0.3, row value weight = 1/sqrt(game length), renormalised to batch mean 1 in the loader |
| V2 | value weight 1.0, same per-game weighting as V1 |
| V3 | V2 + FSF-labelled rows in S2a-approved buckets (cap 10% of rows) + oracle rows (cap 5 repeats). S2a approved 0 buckets, so FSF rows = 0; V3 = V2 + oracle only |
| Oracle training rows | 3,047 (3,363 minus held-out line `f3d5_new` 316); 15,235 instances max; 0.394% of 3,866,847-row reference pool |
| Pool minimum | >= 3,840,000 rows = 15,000 x 256; actual candidate pool 17,145,534 rows |
| Regular pool dirs | `datasets/human_antichess_preflight/prepared/monthly_p1_2026-07_optionB/train_shards_u8` (4,372,768), `.../monthly_p1_2026-08_optionB/train_shards_u8` (4,414,574), `.../monthly_p1_2026-09_optionB/train_shards_u8` (4,359,164). Full4 used 2026-04/05/06, so these are unused. |
| Top-stratum dirs | `.../prepared/top_stratum_v2_2026-07_casefold/train_shards_u8` (1,524,375), `.../top_stratum_v2_2026-08_casefold/train_shards_u8` (1,357,325), `.../top_stratum_v2_2026-09_casefold/train_shards_u8` (1,117,328) |
| Pool total | 13,146,506 regular + 3,999,028 top = 17,145,534 rows |

Gates (all must hold to count as a gain):
- G1 held-out value CE below the per-phase constant in plies 11-60 (state buckets met).
- G2 policy validation CE regression <= 0.003 vs full4 (1.425459).
- G3 held-out oracle exact-WDL accuracy and CE reported; V3 credit only on held-out line `f3d5_new`.
- G4 arena 300 games, 400 reads, flags OFF: pilot vs full4, Elo with 95% CI.
- G5 best pilot only: FSF n1000 rung 300 games at 1,600 reads vs old score 0.2683.

Abort rules: NaN loss; probe CE above step-0 value at 2 consecutive probes after 5k steps; steps/s < 8 over steps 3,000-6,000; grad-clip fraction logged (info only).
Per run: log train value CE vs validation value CE (overfit gap).

## VALUE_PILOT_SFV S6 + V4 proposal — 2026-12-09 (proposed, not approved)

Status: S6 evaluation executed (inference only). V4 is a proposal; no training.

| Item | Value | Evidence |
|---|---|---|
| Clean held-out oracle | 312 of 316; 7 leaked training rows collapse to 4 unique position keys | `diagnostics/logs/sfv_s5_leak_detail.log` |
| All-316 secondary | 316 rows, 160 win / 156 loss (corrected labels) | `diagnostics/logs/sfv_s6_value_eval_oracle_stm.json` |
| Label bug | `oracle_mix.py:28` inverts every black-to-move row; 1,301 / 2,710 exact positions (6,505 rows) inverted in V3 | `datasets/opening_book/book_positions.jsonl` |
| Corrected map | `classification`: won -> +1, lost -> -1, unproven -> None | row `c3e5` depth 1 |
| V3 oracle share | 15,235 / 17,160,769 rows = 0.088778% | `diagnostics/logs/sfv_s5_source_audit.log` |
| V3 oracle value-weight share | 13,550 / 17,159,084 = 0.078967% | oracle shard `value_weights.npy` |
| V3 stored weight | human 0.035, oracle exact 0.035, oracle non-exact 0; x28.5714 => 1.0 / 1.0 / 0 | `human_shards.py:178`, `trainer.py:1014` |
| best validation value CE | V2b 0.899068, V1 0.900554, full4 0.901960, V0 0.904366, V3 0.906361 | `diagnostics/logs/sfv_s6_value_eval.json` |
| G3 clean CE (primary) | full4 0.669328, V1 0.678112, V2b 0.679921, V0 0.685600, V3 0.701175 | same |
| G3 all-316 CE | full4 0.671611, V1 0.679724, V2b 0.681617, V0 0.687540, V3 0.703342 | same |
| G1 outcome | no arm beats the per-phase constant in plies 1-10/11-30/31-60; only 61+ beats it | same |

### V4 execution (V2b + own 3/4-piece TB + verified book oracle)

Status: S0/S1 PASS; S2 FAIL (own TB vs LCTB mismatch 2/10,000);
S3 FAIL (human held-out overlap 1,134 rows); S4 partial. No S6 arm has been launched.
Source ids used by the pool: human 6, book oracle 9, own tablebase solved 3.
All rows below are proposed unless the evidence column says executed.

| Item | Value | Evidence |
|---|---|---|
| V4 base | V2b final `sfv_v2b_seg02_iter1.pth.tar` sha256 `9514e07a...45ebfcf2`; sidecar `e08098f1...56004a`, optimizer_steps 5000 | `diagnostics/logs/v4_s0_preflight.txt` |
| Arms | W0 human-only control; W1 oracle mix + value head only (`outblock.value`, 135,523 / 2,743,821 trainable); W2 oracle mix unfrozen | `beta_chess/trainer.py`, `diagnostics/v4_run_driver.py` |
| Steps | 3 arms x 3 segments x 5,000 = 15,000 each; batch 256; LR 3e-4 constant (decay start 50k, end 65k) | `diagnostics/v4_run_driver.py` |
| Human pool | same V2b top/replay months 2026-07/08/09, top 3,999,028 + replay 13,146,506 = 17,145,534 rows; replay index sha256 `299dba7a...b323fc7` | V2b spec; W0 dry log |
| Oracle target | 1,905,060 rows = 10% of final pool; book 1,333,542 rows (7%), tablebase 571,518 rows (3%) | `diagnostics/v4_s3_build_pool.py` |
| Book unique | 293,894 verified FEN+STM; 266,709 selected at cap 5 (target); 5 OK trees e3Nc6/e3b5/e3c5/e3e6/e3g5 | `datasets/oracle_v4/s1_book_samples.csv` sha256 `81325713...59d71c` |
| Tablebase unique | 3/4-piece own-TB positions; target 114,304 unique = 571,518 / 5; 20% of colour/mirror equivalence classes held out | `diagnostics/v4_s2_tb_dataset.py` |
| Repeat cap | 5 per unique position; policy weight 0; value base lambda_h 0.035 | `beta_chess/v4_mixture.py` |
| Global scale | 28.571428571; human effective value 1.0; oracle wrapper 9.0 -> book/tb effective 9.0 | trainer + `V4MixtureDataset` |
| Value-loss target | oracle rows ~50% of value-loss mass in first 1,000 steps (10% rows x 9 weight / (90% x 1 + 10% x 9)) | S4 measure to confirm |
| Policy | oracle policy weight 0; human policy weights unchanged (same shards, same V2b plan seed 235) | `build_shards(rating_factor=0)` |
| Held-out book | e3c6 whole tree not sampled; f3d5_new line 316 filtered; existing clean 312 is f3d5_new minus 4 leaked keys | `v4_s3_build_pool.py`, `sfv_s6_oracle_eval_build.py` |
| Held-out TB | 20% canonical-class hash plus horizontal/colour/vertical equivalents (absolute encoder) | `v4_s3_build_pool.py` |
| Leak gate | 0 keys of any pool source intersect held-out; API 0, bot 0, held-out accounts 0, frozen 0, duplicate legal 0 | `v4_s3_leak_check.py`, `v4_s3_human_leak.py` |
| G1 | held-out oracle CE <= 0.7 x V2b 0.679921 = 0.475945; sign >= 0.9776 | proposed |
| G2 | human validation value CE <= V2b 0.899068 + 0.005; policy validation CE <= V2b 1.422279 + 0.003 | proposed |
| G3 | 300 games 400 reads flags OFF vs V2b and full4; success lower CI > -20 and point Elo > 0, else no strength evidence | proposed |
| G4 | FSF n1000 at 1,600 reads, 300 games best arm vs V2b old score 0.2683 | proposed |
| Abort | NaN; probe CE above step-0 at two consecutive probes after 5k; <8 steps/s over steps 3,000-6,000 | proposed |
| Time | 15,000 / ~18 steps/s ~14 min per arm plus eval; Oracle path expected slower than V2b 11.6-17.9 steps/s | proposed |

Risk: oracle rows have a different ply/piece distribution. The human validation
gate G2 protects human-like value and policy; G3 protects strength.

## VALUE_V4W_LOOP execution — 2026-12-10 (executed) + V5 proposal (proposed)

Status: S3 round 1 executed and stopped BREAK; S5 audit executed. Nothing approved.

| Item | Value | Evidence |
|---|---|---|
| Round pool | 6,912,000 human + 768,000 Watkins oracle = 7,680,000 rows; 6 x 5,000 steps, batch 256, LR 3e-4 constant, clip 1.0 | `diagnostics/v4w_round_data.py`, `v4w_loop.py` |
| Scales | value 28.571428571, policy 0.25, per-game 1, oracle allowed; oracle lambda_h 0.105, rating_factor 0, reliability 1 | `loop_state.json`, `full_run5_driver.py` |
| Decision thresholds | IMPROVE Elo>0; STALL Elo<=0 and CI contains 0; DEGRADE CI<0; BREAK probe policy CE > BEST+0.01, value CE > BEST+0.02 | `diagnostics/v4w_loop.py` |
| Round 1 result | Elo +44.246 [-11.566,+100.059]; policy CE 1.433899 > 1.422279+0.01; BREAK | `round_1/decision.json`, report |
| S5 LCTB check | seed 236, 5,000 positions, 3/4 pc, depth 12, node cap 10,000, 3 workers; 1,059 resolved, 0 contradictions, 39/50x50 unresolved | `datasets/oracle_v4/v4w_s5_tb_crosscheck_summary.txt` |
| S5 decoder verdict | FAIL: `8/8/8/8/8/4kp2/8/5K2 b - - 0 1` brute Win 15 nodes, own Draw | `diagnostics/logs/v4w_s5_tb_summary.json` |
| S5 book sample | per-file cap 25, stride size//1000, seed 0xC0FFEE+size; 262 sampled, 223 legal+flip, 39 replay failures | `v4w_s5_book_certs.json` |
| V5 shares (proposed) | 90% human 6,912,000; 10% oracle 768,000 = 384,000 book (266,709 uniq) + 384,000 endgame (114,304 uniq) | `v4w_s5_v5_proposal.json` |
| V5 weights (proposed) | human value 1.0, oracle value 0.105, human policy 0.25, oracle policy 0; endgame conditional on decoder fix | same |
| V5 time (proposed) | 30,000 steps at 18.485 steps/s = 27.0 min train; ~82 min with eval+arena | same |

V5 gate: ship **book-only** first; no endgame rows until the own decoder passes a
5,000-position check with 0 contradictions and the book certificate replay gap
(39/262) is fixed. Prior `s3_tb_rows` labels (114,304) are untrusted.


| 2026-12-14 V4W close | BEST r3 `30a85371` vs V2b +88.7 [31.6,145.9], vs full4 +128.3 [69.1,187.4]; r3 vs r2 +60.8 [4.6,117.0] | docs/VALUE_V4W_SESSION_REPORT.md |
| 2026-12-14 king drift | king top-1 .6941/.5902/.5764/.5314 for V2b/r1/r2/r3; KL 0.3 + oracle policy 0.1 reduced but did not stop drift | baseline_*/pilot_eval.json |
| 2026-12-14 book replay | 39/262 FEN failures due to non-tree book parent links (e.g. e2e3_a7a5 node 34); fix NOT applied | diagnostics/logs/v4w_s5_book_certs.json |
| 2026-12-14 LCTB | known KPK position still Draw vs brute Win; 5000-position 0-contradiction test NOT run | diagnostics/v4_s2_decode_check.py |
| 2026-12-14 v4w fixes (proposed) | probe abort delta 0.05 (was 0.01) via `FULL5_PROBE_ABORT_DELTA`; arena 600 games (`--seeds-per-pair 2`, 400 reads, flags off); forced-root fast path arena-only (1 legal move, 0 reads); grad-skip WARN at >5%/segment; watchdog GPU util 40 / power 60 W / mem 3000 MB are WARN, MemAvail 2000 / swap 4096 / disk 25 / temp 85 are FAIL; max 3 new rounds; no control round | diagnostics/v4w_loop.py, full_run5_driver.py:137, tools/v4w_watchdog.py, evaluation/arena.py |
| 2026-12-14 Watkins pool (proposed) | METHOD B random descents: 29,465 nodes/s on 1,000,000 nodes of `easy12.done` (33.94 s) is below the 50,000/s METHOD A bar; walks 4-60 plies, tree weight sqrt(node count), ply buckets 1-10/11-20/21-30/31+, per-key cap 4 repeats, same key different label dropped+counted, earlier-round overlap allowed and reported, collect cap 1,500 s / 30M walks; `--oracle-share 0.05/0.10/0.20` -> 363,790 / 768,000 / 1,728,000 rows | diagnostics/v4w_round_data.py:234-278, diagnostics/v4w_watkins_registry.py |
