# Antichess supervised adaptation plan from iter235

Status: revised plan and diagnostic audit. No training, self-play, replay,
downloads, production-pointer changes, architecture changes, oracle ingestion,
or repository edits were performed. `datasets/` is empty, so every command
below is specified but was not executed.

Inputs reviewed:

- Repository: `/home/youpiter/work/betachess/BetaChess-main`
- Git root: `/home/youpiter/work/betachess`
- Production checkpoint: `model_data/current_net_b8c128_iter235.pth.tar`
- Checkpoint SHA-256: `b20d78c14799cdb31a1bf33831d4823603985d7f9ef64abae65d8c4738a49d88`
- Active model in `settings.json`: b8c128, 8 residual blocks, SE16, policy32, FC64
- Architecture in `config.py` defaults differs: 12 blocks, 256 channels, SE64.
  Every checkpoint run must use checkpoint `model_config` or `--arch-report`;
  dataclass defaults must not silently construct a different net.

## 1. Scope and invariants

Training uses exactly two supervised sources:

| Source | Policy target | Outcome target | Moves-left / Q | Training use |
|---|---|---|---|---|
| `human` | One-hot actual human move | WDL from game result | None | Policy primary; value low weight |
| `oracle_value` | None; policy weight zero | Verified direct WDL | None | Value only |
| self-play / RL | Forbidden | Forbidden | Forbidden | Not used |
| `lichess_bot`, `anti-bot`, `VariantsBot`, `ToromBot` | Forbidden | Forbidden | Forbidden | Not used as training rows |
| `watkins`, `book`, `solved`, `opening_book` | Forbidden as main targets | Forbidden as main targets | Forbidden | Evaluation, fixtures, or post-training checks only |

The prior plan's trusted-bot policy priority is intentionally not applied:
bot rows are out of scope, and the trusted oracle reference is value-only.
Human policy remains the only policy supervision. The previously resolved
accounts `variantsbot`, `torombot`, and `anti-bot` are not loaded; they must
not be merged into `human` or `lichess`.

Human-vs-bot games are allowed only for the human side. Bot-side positions
are never emitted. Such rows remain `human` rows with `opponent_is_bot=true`;
they are not bot training rows.

Global invariants:

1. One epoch per iteration.
2. Split by `GameId` before position extraction.
3. No row may be sourced as both `human` and `oracle_value`; human outcome
   and oracle outcome are never combined in one row.
4. No bootstrapped Q target. No self-play target.
5. No architectural change in the first adaptation.
6. No change to the production pointer without a separate promotion decision.
7. Oracle value data is admitted only after independent verification.
8. Historical missing gradients and activations stay `NOT COLLECTED`.

## 2. Inventory by implementation and test

Verdicts are implementation-based, not filename-based.

| Area | Existing implementation | Tests | Verdict |
|---|---|---|---|
| Loss | `beta_chess/loss.py::ChessLoss.forward`: sparse/dense policy CE, WDL CE, moves-left SmoothL1, per-row weights, batch mean | `tests/test_core.py::test_loss_handles_mixed_moves_left_batch`, `test_chess_loss_respects_zero_value_weight`; `tests/test_columnar.py::test_sparse_vs_dense_loss_equal`, `test_chess_loss_sparse_and_dense_paths`; `tools/loss_parity.py` | PARTIAL: no active-head normalization; no per-head gradient isolation |
| Q semantics | `trainer.train` mixes `value=(1-q_w)*z+q_w*q`; `get_q_loss_weight`; `wdl_to_q` | No direct test of the training mix; `wdl_to_q` is covered indirectly | PARTIAL: Q is an input blend, not a loss; q defaults to z |
| Source provenance / bot filter | `data_generation/readers.py::game_to_rows` emits both sides with no mover identity | `tests/test_importers.py` covers filters, not mover-level bot exclusion | MISSING: a human-vs-bot game emits bot-side rows |
| Weighting | `_source_weights`, row `policy_weight`/`value_weight`, `SourceQuotaBatchSampler`, `describe_columnar` | `test_dict_row_can_use_move_index_and_source_weights`; `test_source_quota_sampler_respects_quotas`, `test_source_quota_sampler_empty_source`, `test_source_quota_sampler_full_epoch_coverage` | PARTIAL: `human` code silently gets `unknown` weights; no sub-source accounting |
| Replay | `load_some_previous_games`; `replay_capacity.py`; `replay_contribution.py` | `tests/test_replay_capacity.py`, `tests/test_replay_provenance.py`, `tests/test_replay_contribution.py`, `tests/test_sampling_ledger.py` | NOT APPLICABLE: replay is prior self-play only |
| Gradients | `trainer` pre-clip total norm; `gradient_audit.scan_named_grads`; `diagnostics.grads_by_layer` | `tests/test_gradient_audit.py` has scan/finite/default/nonfinite tests | PARTIAL: only global norm; per-layer audit is opt-in and per-head/source absent |
| Activations | `trainer._sample_activations`; `diagnostics.sample_layer_stats`; `tools/activation_probe.py` | `tests/test_activation_probe.py`; `test_generate_diagnostics.py::test_availability_never_fabricates_activation` | PARTIAL: default off, validation-only, one batch, eval mode |
| SE activity | `model.SqueezeExcitation`; hooks capture `fc1`/`fc2` linears | No dedicated SE test | PARTIAL: gate sigmoid scale/bias/saturation not measured |
| Dropout | Fixed modules in `model.py`: 0.15 residual, 0.1 policy/value/moves-left | `tests/test_models.py` checks outputs, not masks | PARTIAL: no mask telemetry, no eval-determinism test |
| Weight decay | AdamW in `trainer.train`, one parameter group | No direct test | PARTIAL: 1-D/BN/bias decay not separated |
| Symmetry | `diagnostics.filter_cosine_similarity`, `channel_grad_similarity`, `channel_grad_degeneracy`; `tools/weight_symmetry.py`; `encoding.flip_policy_lr` | Dense flip only; no direct symmetry-tool test | PARTIAL / BROKEN: tool is stale on ColumnarData; sparse augmentation raises |
| Entropy / diversity | `policy_target_stats`; `evaluation.metrics.holdout_policy_metrics`; `tools/activation_analysis.py` prediction entropy | `test_policy_target_stats_uniform_entropy`, `..._concentrated_lower_entropy`, `..._empty`; WDL diagnostics tests | PARTIAL: target entropy only; no per-source prediction diversity in lifecycle |
| Profiling | `trainer` step timers and VRAM; `tools/bench_data.py`; `tools/perf_iteration.py`; `tools/performance_decomposition.py` | `tests/test_perf.py`; `tests/test_performance_decomposition.py` | EXISTS for coarse stages; no per-phase gradient/SE/optimizer decomposition |
| Search correctness | `search/mcts.py`; `search/native_search.py`; `search/common.py`; frozen search suite and corrected benchmark | `MCTSTests`; `tests/test_native.py`; `tests/test_tt_clock_reuse.py`; `tests/test_search_quality.py` | PARTIAL for evaluation; not a training target |
| Game split / leakage | None. Trainer splits rows 85/15 after shuffle. | No game-split test | MISSING |
| Oracle verification | None | None | MISSING |
| One-epoch enforcement | `config.training.num_epochs`; pipeline preflight expects a fixed epoch count | No test for `num_epochs==1` | PARTIAL |

### Tool defects that affect the plan

- `tools/audit.py` catches sub-tool failures into `audit.json`; a broken
  diagnostic can look like a completed audit. It must not be a hard gate until
  failures become fatal and tested.
- `tools/weight_symmetry.py`, `tools/reliability.py`, and
  `tools/tiny_overfit.py` still use row-list indexing after the ColumnarData
  migration. They are stale and have no direct tests.
- `tools/error_slices.py` is ColumnarData-aware but hard-codes only `selfplay`
  and `lichess`; it has no direct test.
- `diagnostics.grads_by_layer` backprops a synthetic summed MSE. It is not the
  configured training loss and must never be labeled as training gradient.
- `generate_diagnostics` labels per-layer gradients `BACKFILL_AVAILABLE`.
  That is static recomputation, not historical training telemetry. This plan
  treats all historical per-layer/head/source gradients as `NOT COLLECTED`.
- `activation_probe` works with ColumnarData but requires frozen inputs that
  are absent. It must not turn an empty probe into a pass.

## 3. Diagnostic coverage matrix

Status definitions:

- `EXISTS`: implementation and a meaningful validation test exist.
- `PARTIAL`: implementation exists, but a required quantity or validation is
  missing.
- `MISSING`: no implementation.
- `NOT APPLICABLE`: deliberately out of scope.
- `NOT COLLECTED`: historical data does not exist and must not be reconstructed.

Cost: `L` = seconds per run; `M` = minutes; `H` = an hour or more.
`L` diagnostics are always on; `M/H` diagnostics run at iteration end or on a
sampled step.

| Diagnostic | Status | Exact entry point | Required telemetry | Cost | Failure definition | Validation test |
|---|---|---|---|---|---|---|
| Loss and target math | PARTIAL | `beta_chess/loss.py::ChessLoss.forward`; `tools/loss_parity.py` | Per-head CE; active rows; WDL class counts; policy support; row weights | L | Any NaN/Inf; sparse-vs-dense delta >1e-5; invalid WDL; nonzero loss from a zero-weight head | Existing parity tests plus `test_loss_component_isolation` |
| Q semantics | PARTIAL | `trainer.train` value mix; `get_q_loss_weight`; `wdl_to_q` | `q_loss_weight`; `max_abs(q-z)`; value target identity | L | `q_loss_weight != 0`; any q value consumed; any bootstrapped target | `test_q_zero_weight_equals_z` |
| Mover provenance / bot exclusion | MISSING | `data_generation/readers.py::game_to_rows`; new human-supervised importer | Mover title/account ID; side; `opponent_is_bot`; rejected bot rows; bot-vs-bot drops | L | Any row whose mover is a bot; any bot-vs-bot game admitted; missing mover identity | `test_no_bot_mover_rows`; `test_bot_vs_bot_dropped` |
| Weighting and source mix | PARTIAL | `_source_weights`; `ColumnarData.policy_weights`; `SourceQuotaBatchSampler`; `describe_columnar` | Per-head/source weight sums; active counts; realized quota; effective contribution; positions/game distribution | L | Oracle policy weight >0; human policy contribution <0.99; denominator uses sum of weights instead of active-row count; quota error >1 row; longest 1% of games >10% of rows; sweep direction does not match coefficient | Existing quota tests plus `test_weight_sweep_is_monotone`; `test_quota_largest_remainder` |
| Replay | NOT APPLICABLE | `load_some_previous_games`, `replay_capacity.py` | `replay_rows_loaded`; origin kind | L | Any replay row loaded | `test_supervised_pool_has_zero_replay` |
| Training gradients | PARTIAL | `trainer.train` pre-clip `clip_grad_norm_`; `gradient_audit.scan_named_grads` | Global and per-layer grad norm; per-head grad norm; per-source sampled grad norm; shared-trunk policy/value grad norms and cosine; nonfinite count | L for global/M for per-head/source | Nonfinite; active head zero grad; oracle policy grad nonzero; human-value suppression not monotone; trunk policy/value cosine < -0.5 | Existing `tests/test_gradient_audit.py` plus `test_head_source_gradients` |
| Activations | PARTIAL | `trainer._sample_activations`; `diagnostics.sample_layer_stats`; `tools/activation_probe.py` | Per-layer mean/std/dead%/participation ratio; probe hash | M | NaN; dead fraction >50%; participation ratio drop >30% versus iter235 | `tests/test_activation_probe.py` plus `test_probe_manifest_matches_checkpoint` |
| SE activity | PARTIAL | `model.SqueezeExcitation.forward`; hook after scale/bias split; new probe in `tools/supervised_diagnostics.py` | Sigmoid scale mean/std/p01/p99; bias; saturation fraction; gate grad norm | L/M | >95% of gates saturated (<0.01 or >0.99), std <1e-4, or zero gate grad | `test_se_gate_stats` |
| Dropout | PARTIAL | `model.ResBlock.drop`, `OutBlock.policy_drop`, `OutBlock.value_drop`, `OutBlock.moves_left_drop`; new mask hook in the diagnostic wrapper | Realized mask rate by module; train/eval delta | L | Rate differs from configured by >0.03; eval output nondeterministic; all units dropped | `test_dropout_rates_and_eval_determinism` |
| Weight decay | PARTIAL | `trainer.train` AdamW construction; `diagnostics.weight_norm`; new decay decomposition in the diagnostic wrapper | Per-parameter and per-group weight norm; decay-attributable delta; 1-D/BN/bias split | L | Decay effect differs from configured by >5%; >2% norm drop without loss improvement; 1-D decay rate unrecorded | `test_adamw_decay_decomposition` |
| Symmetry / duplicate units | PARTIAL | `diagnostics.filter_cosine_similarity`, `channel_grad_similarity`, `channel_grad_degeneracy`; `tools/weight_symmetry.py` | Duplicate filter fraction; max cosine; lockstep channel fraction; dead channels | M | Duplicate fraction >1% or >20% above iter235; max cosine >0.999; lockstep >0.5% | `test_weight_symmetry_columnar`; `test_sparse_augmentation_raises` |
| Entropy / diversity | PARTIAL | `policy_target_stats`; `evaluation.metrics.holdout_policy_metrics`; `tools/activation_analysis.py` | Policy support contract (expected 1); prediction entropy/top1; move-frequency coverage; WDL class balance | L/M | Prediction entropy drop >30%; one move >50% on a probe; one WDL class >90%; unique moves <25% of baseline | Existing policy-target tests plus `test_prediction_diversity` |
| Profiling | EXISTS | Trainer step timers; `tools/bench_data.py`; `tools/perf_iteration.py`; `tools/performance_decomposition.py` | Data/fwd/bwd/gap; p50/p99; throughput; peak VRAM | L/M | Step time >1.2x budget; data+gap >20% of step; VRAM >90%; p99 >2x median | `tests/test_perf.py`; `tests/test_performance_decomposition.py` |
| Search correctness | PARTIAL (evaluation only) | `search/mcts.py`; `search/native_search.py`; `tools/benchmark_search_corrected.py`; `tools/benchmark_search_quality.py` | Legal-root support; terminal/Q sign; seeded determinism; TT/clock reuse; suite thresholds | H | Illegal move; wrong Q sign; nondeterminism; TT reuse error; suite threshold regression | MCTS/native/TT tests plus frozen search suite |
| Game split / leakage | MISSING | No entry point; trainer row split | GameID split manifest; canonical-FEN overlap; eval-suite overlap | L/M | Any GameID or canonical FEN across train/val/eval; duplicate archive copy | `test_game_split_disjoint`; `test_eval_fen_not_in_train` |
| Oracle verification | MISSING | No entry point | Engine/version/hash; depth/nodes; side-to-move perspective; raw score; mapped WDL; confidence; coverage | H | Missing provenance; unvalidated cp-to-WDL mapping; ECE >0.10; coverage <95% | `test_oracle_manifest_schema`; calibration on frozen verified set |
| One epoch / LR / forbidden sources | PARTIAL | `settings.json`, `trainer.train`, `pipeline._run_preflight` | `effective_epochs`; optimizer steps; first/last LR; per-source row counts | L | `effective_epochs != 1`; first-epoch LR <0.9x configured; any self-play, bot, replay, book, solved, or opening-book training row | `test_one_epoch_lr_and_forbidden_sources` |
| Historical gradients/activations | NOT COLLECTED | `generate_diagnostics._build_availability` | None | 0 | Any historical head/source gradient or activation reported as measured | `test_availability_never_fabricates_activation`; snapshot assertion |

## 4. Revised target contract

### 4.1 Sources and loader changes

`SOURCE_CODES` currently has `human=6` and `lichess_bot=8`. Add a distinct
`oracle_value=9`. Do not reuse `human_data_dir`: it is loaded as `lichess`
today. Add explicit supervised directories, for example
`datasets/human_antichess_supervised` and `datasets/oracle_value`, and load
them as `human` and `oracle_value`.

Required code changes before any run:

1. Add an explicit `human` case to `_source_weights`; the current fallback
   silently gives human rows `unknown` weights `(1.0,1.0,0.0)`.
2. Add an explicit `oracle_value` case with `(0.0, 1.0, 0.0)`.
3. Reject unknown source codes with a hard error. Do not fall back to
   `unknown`.
4. Set every other source weight to zero for this run, including
   `lichess_bot`.
5. Do not load the bot accounts. No bot shards, no bot rows, no bot holdout.
6. Bake admission and quality weights into per-row weights; keep source
   defaults at `(1,1,0)` for admitted human rows and `(0,1,0)` for oracle rows.
   `lambda_h` and `lambda_o` are applied by source in the loss, not by per-row
   weights. Assert that source defaults are not multiplied a second time.
7. Load only the two supervised directories. Pass an explicit source allowlist
   or set the other source directories empty. Zero weights alone is
   insufficient: unlisted rows would still consume batch slots and could be
   sampled by the quota fill.
8. Do not point the existing `human_data_dir` at the new human set. It is
   tagged `lichess`; use a new `human_supervised_data_dir` and leave or set
   `human_data_dir` empty for this run.

### 4.2 Human row contract

One row per human position. Required fields:

- `state`: `(8,8,16)` float32, Antichess side-to-move encoding.
- `move_index`: one-hot actual human move; policy support exactly 1.
- `value`: WDL from the side-to-move perspective at that position.
- `game_id`: opaque Lichess game ID.
- `player_id`: mover's account ID.
- `player_rating`: mover rating, or null with `rating_status`.
- `opponent_rating`: opponent rating, or null with `rating_status`.
- `time_control`: raw and parsed initial seconds/increment.
- `speed`: bullet/blitz/rapid/classical/ultrabullet.
- `termination`: normal/resign/timeout/aborted/other.
- `ply`: full-move index.
- `clock_remaining`: both clocks if available.
- `analysis`: present/absent, engine, depth; not a policy target.
- `source_export`: archive/user-export identifier.
- `game_result`: 1-0, 0-1, or 1/2.
- `opponent_is_bot`: true when the human faced a bot. The mover is never a
  bot; a bot-side row is rejected before serialization.

Admission:

- Antichess only; replay the game and reject illegal or standard-chess rows.
- Average of both players' ratings >=1500. If either rating is missing or
  provisional, keep the row only in a quarantined tier until audited.
- Exclude hyperbullet and ultrabullet. Initial time <30 seconds is excluded.
- Exclude aborted, invalid, or zero-ply games.
- Mover-level bot exclusion. A game may have a bot on one side; that game may
  contribute only positions where the side to move is a verified human.
  Reject any row whose mover has `title=BOT` or whose account ID is in the
  known bot set (`variantsbot`, `torombot`, `anti-bot`, plus any manifest bot
  list). Drop bot-vs-bot games entirely. Human-vs-bot games keep only the
  human side, set `opponent_is_bot=true`, and use candidate value reliability
  0.5 pending audit. Never emit a position for the bot side.
- Deduplicate by `game_id` across archive and user exports. Keep the copy
  with clocks and analysis; record a conflict if the copies disagree.
- Split by `game_id` before extracting any positions: 85/15 train/validation
  by a seeded hash. All positions from a game go to one side.
- Canonical position key: FEN fields 1-4; add halfmove clock for
  clock-sensitive checks; add repetition history when available.
- No row may be sourced as both `human` and `oracle_value`. Human rows use
  their human outcome; they do not receive an oracle value.

### 4.3 Oracle row contract

An oracle row contains:

- `state`, side-to-move.
- Direct WDL target: 1.0/0.0/0.0, 0.0/1.0/0.0, or 0.0/0.0/1.0.
- `oracle_engine`, `oracle_version`, `oracle_hash`.
- `depth`, `nodes`, `seldepth`.
- Raw score and score type (mate/tablebase/centipawn).
- Side-to-move perspective explicitly recorded.
- `coverage_ok`, `confidence`, `verification_batch`.
- `source_position_id`, canonical FEN.

Rules:

- No policy target; policy weight exactly 0.
- No moves-left target.
- No Q target.
- One WDL label per row. No soft labels unless calibrated on Antichess.
- If the source gives centipawns, reject it unless a separate Antichess
  calibration has been verified. Standard-chess cp-to-WDL mappings are not
  admissible.
- Independent verification sample of at least 1,000 positions: engine
  identity, perspective, terminal cases, and calibration. Promote the oracle
  source only if ECE <=0.10, sign accuracy >=0.90, and coverage >=0.95.
- Until that gate passes, oracle rows are not loaded.

### 4.4 Forbidden targets

- Bot moves and bot outcomes.
- Self-play policy or value.
- Engine analysis PV as a policy distribution.
- Watkins/book/solved/opening-book positions as training targets.
- Bootstrapped Q, TD, or any RL target.
- Moves-left from any external source.

## 5. Revised loss contract

Use active-head means with source-normalized value means, not a whole-batch
mean:

```text
L = 1.5 * [ sum_i m_p(i) * wp(i) * CE_policy(i) / max(1, sum_i m_p(i)) ]
  + 0.5 * [ lambda_h * ( sum_i m_h(i) * wv_h(i) * CE_WDL(i) / max(1, sum_i m_h(i)) )
          + lambda_o * ( sum_i m_o(i) * wv_o(i) * CE_WDL(i) / max(1, sum_i m_o(i)) ) ]
  + 0.0 * L_moves_left
```

Definitions:

- `m_p(i)=1` only for admitted human rows with a valid one-hot move target.
- `m_h(i)=1` for admitted human rows with valid WDL.
- `m_o(i)=1` for verified oracle rows with valid WDL.
- `CE_WDL` is the 3-class cross-entropy. The value head already outputs WDL.
- `lambda_h` is the human value coefficient: 0.02, 0.035, or 0.05.
- `lambda_o=1.0` is the trusted oracle reference coefficient.
- Human and oracle value means are normalized separately. The effective
  human/oracle value ratio is therefore `lambda_h / lambda_o`, independent of
  the human/oracle row count.
- `L_moves_left=0` for all rows. Do not let missing moves-left gradients
  enter the batch mean.
- `q_loss_weight=0`; ignore `q_values`; no Q loss.

Implementation requirement: `ChessLoss.forward` currently has no source
argument. It must receive `sources` or a per-source mask, or be wrapped by a
source-aware criterion. Do not emulate `lambda_h` by multiplying per-row
`value_weight` and then dividing by the total weight; that is the cancellation
path this contract forbids.

Human policy weight:

```text
wp = rating_factor * length_factor * speed_factor
```

Candidate values, experimental and not validated quality estimates:

| Factor | Candidate |
|---|---|
| mover rating 1500-1999 | 0.50 |
| mover rating 2000-2199 | 0.75 |
| mover rating 2200+ | 1.00 |
| mover rating below 1500 in an otherwise eligible game | 0.25 |
| full-move length <25 | 0.40 |
| full-move length 25 to <50 | 1.10 |
| full-move length >=50 | 1.00 |
| bullet | 0.70 |
| blitz | 1.00 |
| rapid/classical | separate, pending inventory |

Human policy targets are one-hot, so target entropy is 0 and support is 1 by
construction. Do not use target entropy as a diversity or collapse signal.
Use prediction entropy, top1 concentration, unique move coverage, and frozen
probe behavior. `policy_target_stats` remains a target-contract check: support
must be exactly 1 for every admitted human row.

Human value weight:

```text
wv_h = outcome_reliability
termination_reliability = 1.0 normal; 0.5 resign/timeout (pending audit)
opponent_reliability = 1.0 human opponent; 0.5 bot opponent (pending audit)
outcome_reliability = min(termination_reliability, opponent_reliability)
lambda_h in {0.02, 0.035, 0.05}
```

Oracle value weight:

```text
wp = 0.0
wv_o = 1.0
lambda_o = 1.0
```

Normalization rules:

- Each source mean divides by the count of active rows in that source, not by
  the sum of weights. Dividing by the sum of weights would cancel the
  suppression sweep.
- Do not multiply source-level weights and per-row weights. One layer only.
- Policy and value are normalized independently. Oracle rows must not dilute
  the human policy mean.
- Source-normalized value means keep the human/oracle coefficient ratio fixed
  even when the row mix changes. Sampling quotas control compute and exposure;
  loss coefficients control gradient share.
- `moves_left` is a separate auxiliary head and stays zero-weighted. It must
  not receive gradients from external rows.
- Report `sum(wp)`, `sum(wv)`, active counts, and effective contribution by
  source. Never report only configured coefficients.

Expected nominal shares with source-normalized value means (before measured
source-mean CE and outcome-reliability differences). These are within-head
shares, not shares of the total loss:

| Source | Policy-head share | Value-head share |
|---|---:|---:|
| Human, `lambda_h` 0.02 / 0.035 / 0.05 | 1.00 | 0.0196 / 0.0338 / 0.0476 |
| Oracle, `lambda_o=1.0` | 0.00 | 0.9804 / 0.9662 / 0.9524 |
| All other sources | 0.00 | 0.00 |

With unit CE and the `1.5` policy / `0.5` value head weights, total-loss shares
are: human policy 74.63 / 74.35 / 74.07%, human value 0.50 / 0.87 / 1.23%,
oracle value 24.88 / 24.78 / 24.69% for `lambda_h` 0.02 / 0.035 / 0.05.
Actual CE changes these; report measured, not nominal, shares.

The human value share is intentionally small but nonzero. The absolute human
value gradient remains small and increases with `lambda_h`; the relative
human/oracle value contribution moves monotonically. The sweep must be checked
on actual loss components, not inferred from configuration. If either source
has no active rows, report the ratio as undefined rather than substituting
configuration values.

### 5.1 Sampling quotas and long-game control

Source sampling quotas are separate from loss coefficients:

```text
source_batch_quotas = {"human": 0.80, "oracle_value": 0.20}
```

- These quotas control rows per batch, not gradient share. Do not convert them
  into per-row loss weights.
- If oracle verification has not passed, use `{"human": 1.0}` and no oracle
  rows.
- Enforce exact quotas with a largest-remainder allocation, not the current
  `int(quota*batch)` plus arbitrary fill. With batch 256, the realized counts
  must be 205/51 or 204/52, not an unbounded fill. Record realized counts and
  assert the error is at most 1 row per source.
- The sampler must distinguish `human` and `oracle_value`. It must not collapse
  oracle rows into `lichess` or `human`.
- Cap positions per game at 120 candidate maximum; if a game exceeds it, take
  a deterministic evenly spaced ply sample. This limits long-game dominance
  without adding a second length weight. Do not use `1/game_length` row
  weights; that would interact with `length_factor`.
- Report positions-per-game p50/p95/p99, maximum, and the fraction of rows
  from the longest 1% of games. If the longest 1% exceeds 10% of rows, lower
  the cap before training.
- Do not use source quotas to compensate for loss weights. Quotas answer "how
  many rows"; coefficients answer "how much each row's head contributes."

## 6. Q, moves-left, replay, regularization

Q:

- `q_loss_weight=0` is mandatory.
- Do not construct `q_value`; do not let the trainer blend it.
- Report `max_abs(q-z)` and assert any consumed q is zero.
- There is no stand-alone Q head or Q loss in the current architecture.

Moves-left:

- Weight 0 for human and oracle.
- Do not synthesize moves-left from ply or game length.
- Keep the head present but inactive in this adaptation.
- A separate future experiment may train it from human games only after a
  target-semantics audit.

Replay:

- Disable self-play replay. `load_some_previous_games` is not applicable.
- If prior human shards are reused, label them as `human` with their original
  game IDs and apply the same admission weights. Do not call them replay.
- Reject any run with `replay_rows_loaded > 0`.

Regularization:

- Keep dropout as-is for the first adaptation: 0.15 residual, 0.1
  policy/value/moves-left.
- Keep AdamW `weight_decay=0.01`, `amsgrad=false`, and the current single
  parameter group for the first adaptation. Record that biases and BatchNorm
  parameters are decayed; this is a known deviation, not a silent fix. A
  decay-exclusion ablation is P1, not part of the first run.
- Keep gradient clipping at 1.0.
- Keep `augment_symmetry=false`. Sparse policy augmentation raises in
  `BoardData.__getitem__`; do not enable it.
- Do not change architecture, SE width, or head sizes.

One epoch:

- Set `training.num_epochs=1`.
- Pass `expected_epochs=1` to `_run_preflight`.
- Disable curriculum, source phases, and replay.
- Do not use the current cosine/warmup path. With `num_epochs=1` and
  `warmup_epochs=5`, `SequentialLR` never leaves warmup and the first epoch
  runs at roughly `0.001 * base_lr`. Use a constant base LR for the first
  adaptation: set `lr_scheduler="step"`, `lr_step_size=1`, `lr_gamma=1.0`,
  or add an explicit constant-LR branch. Record first and last epoch LR;
  fail if the first-epoch LR is below `0.9 * configured_lr`.
- Validation runs on the final epoch.
- Expected optimizer steps = `ceil(N_train_rows / batch_size)` with
  gradient accumulation 1, assuming no drop-last remainder, where
  `N_train_rows` includes human and any verified oracle rows. Record the
  actual count.

## 7. Diagnostics: one command, one iteration and a range

Add one wrapper: `tools/supervised_diagnostics.py`.

It composes existing tools but does not hide their failures:

- `pipeline._run_preflight` for one-epoch and source checks.
- `tools/architecture_report.py` for checkpoint/active-config identity.
- `tools/activation_probe.py` for per-layer and head probes.
- `beta_chess.gradient_audit` for per-layer finiteness.
- A new per-head/per-source gradient probe, including shared-trunk
  policy/value gradient norms and cosine.
- A new SE gate probe.
- A new dropout/weight-decay probe.
- `tools/weight_symmetry.py` after repairing it for ColumnarData.
- `tools/error_slices.py` after adding `human` and `oracle_value`.
- `tools/benchmark_search_quality.py` with the frozen suite.
- A new leakage/game-split check.

Required inputs:

```text
--iterations 235
--run-root runs
--human-manifest datasets/human_antichess_supervised/manifest.json
--oracle-manifest datasets/oracle_value/manifest.json
--suite search_quality_suite.json
--out diagnostics/supervised
--mode all
```

Modes: `preflight`, `training`, `checkpoint`, `all`.

Behavior:

- For each iteration, read live `runs/iter_N/supervised_telemetry.jsonl`
  and `runs/iter_N/activations.jsonl` if present.
- If a file is absent, emit `NOT_COLLECTED` with the reason. Never compute a
  historical substitute and label it measured.
- Static checkpoint probes are labeled `CURRENT_CHECKPOINT_ONLY`; they are
  not historical training telemetry.
- Any sub-tool failure is fatal for `--mode all`. No silent
  `audit.json` catch.
- Write `summary.json`, `coverage_matrix.csv`, and `failures.jsonl`.

Single iteration:

```bash
python tools/supervised_diagnostics.py --iterations 235 --mode all \
  --run-root runs \
  --human-manifest datasets/human_antichess_supervised/manifest.json \
  --oracle-manifest datasets/oracle_value/manifest.json \
  --suite search_quality_suite.json \
  --out diagnostics/supervised
```

Range:

```bash
python tools/supervised_diagnostics.py --iterations 235-239 --mode all \
  --run-root runs \
  --human-manifest datasets/human_antichess_supervised/manifest.json \
  --oracle-manifest datasets/oracle_value/manifest.json \
  --suite search_quality_suite.json \
  --out diagnostics/supervised
```

Current fallbacks are insufficient:

- `python tools/audit.py --iter 235` requires holdout data, uses stale
  sub-tools, and hides failures.
- `python tools/generate_diagnostics.py --start-iter 235 --end-iter 239
  --all` aggregates historical JSONL only. It cannot create per-head
  gradients or activations.

## 8. Historical evidence policy

For iter235 and earlier:

- `grad_norm_mean` and `grad_norm_max` are global pre-clip norms from the
  lifecycle record. They are not per-head or per-source gradients.
- Per-layer, per-head, and per-source gradients are `NOT COLLECTED`.
- Activations are `NOT COLLECTED` unless `runs/iter_N/activations.jsonl`
  exists from a run that explicitly enabled `diagnostics.log_activations`.
  No such historical files are present in the reviewed tree.
- `grads_by_layer` output is a synthetic-MSE probe, not training gradient.
- `generate_diagnostics` "BACKFILL_AVAILABLE" is a static recomputation
  label, not a measurement.
- Do not infer missing values from weights, loss curves, or architecture.
- Do not backfill, interpolate, or claim significance.

This policy is testable:
`tests/test_generate_diagnostics.py::test_availability_never_fabricates_activation`
and a new snapshot test must fail if a historical cell is reported as
measured.

## 9. Short adaptation experiment

Run only after the P0 gates pass and only with separate approval.

Arms:

| Arm | Data | Purpose |
|---|---|---|
| A | iter235 unchanged | Control |
| B | Human only, uniform weights | Data baseline |
| C | Human only, quality weights | Weighting effect |
| D | Human weighted + verified oracle value-only | Oracle value effect |

Budget:

- 3 iterations per arm, one epoch per iteration.
- Same validation split and same total row budget.
- B and C use 100% human rows. D uses 80% human + 20% oracle rows, so its
  human policy exposure is 80% of B/C. Source-normalized value means keep the
  human/oracle value coefficient ratio fixed, but they do not remove the
  policy-exposure difference. Report this confound.
- If the oracle effect is decision-relevant, add D0: the same 80/20 row mix
  with `lambda_o=0`. D0 isolates the value supervision from the row-mix
  change.
- Do not change architecture, dropout, weight decay, SE width, or search.

Evaluation:

- Human policy by rating band: CE, top1, legal mass, calibration.
- Human policy by speed: bullet, blitz, rapid/classical if available.
- Human value reliability: Brier, ECE, sign accuracy, by source.
- Oracle value reliability: calibration, coverage, failure cases.
- WDL class behavior: won/lost/unproven, confusion, class collapse.
- Prediction diversity: entropy, top1 concentration, unique move coverage.
- Frozen theory and self-play suites; search-quality thresholds.
- Leakage/game-split audit and forbidden-source audit.
- Report absolute and relative gradient contributions by head and source.
- Report actual `optimizer_steps` and `samples_per_s`; match where possible.

Promotion rule:

- Human imitation improvement alone is not a promotion criterion.
- No promotion if any P0 gate fails.
- No promotion if oracle calibration fails.
- No promotion if the policy becomes more concentrated without a matching
  suite or reliability gain.
- The first adaptation is an experiment, not a production candidate.

## 10. Prioritized gaps

### P0: block training

1. `human` source weights currently fall through to `unknown`. Add an explicit
   case and a hard-fail test.
2. No oracle value source, no zero-policy enforcement, no provenance schema.
3. No mover-level bot filter. The current game importer emits rows for both
   sides, so a human-vs-bot game also produces bot training rows. Add the
   per-position mover filter before producing `human` rows.
4. Loss is a whole-batch mean with no active-head normalization; the sweep
   can be diluted by oracle rows.
5. No game-level split or dedup. The trainer's 85/15 row split leaks positions.
6. One-epoch mode is not enforced; preflight expects a different epoch count,
   and the cosine/warmup path never reaches base LR in one epoch.
7. Replay defaults are self-play-only but still active; a run can load
   forbidden rows.

### P1: block interpretation

8. No per-head or per-source gradient telemetry. Global norm cannot show
   whether human value suppression worked.
9. No SE gate telemetry; activation hooks capture linear outputs but not the
   sigmoid scale/bias.
10. No dropout or weight-decay telemetry; all parameters share one AdamW group.
11. `weight_symmetry`, `reliability`, and `tiny_overfit` are stale on
    ColumnarData; `audit.py` hides their failures.
12. No prediction-entropy/diversity metric in the lifecycle, and no
    per-source value calibration.

### P2: before promotion

13. Search correctness has tests but no single frozen legal-root/Q-perspective/
    determinism suite across all modes. It is evaluation-only here.
14. No single diagnostic wrapper for an iteration and a range; existing
    single/range commands are incomplete and can mislabel static probes as
    historical telemetry.

## 11. Non-actions

- No training was launched.
- No self-play was run.
- No bot account games were downloaded into the work directory.
- No oracle data was ingested.
- No shards or manifests were created.
- No production pointer, checkpoint, dataset, or restored source was changed.
- No architecture or loss code was edited.
- No historical gradient or activation was backfilled.
- No broad download was performed.

The only external artifacts are the prior Lichess API metadata and three
sample PGNs under `/tmp/opencode/bot_samples`, used to resolve account IDs and
confirm export fields. They are not training inputs.
