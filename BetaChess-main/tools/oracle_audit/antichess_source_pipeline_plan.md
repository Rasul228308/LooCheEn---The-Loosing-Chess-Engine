# Antichess source-aware adaptation — audit and unexecuted plan

Status: **planning/audit only**. No training, no broad download, no production pointer/data/checkpoint change, no architecture change. Only Lichess public metadata and three small PGN samples were fetched.

Repo: `/home/youpiter/work/betachess/BetaChess-main` (Git root `/home/youpiter/work/betachess`).
Production pointer: `training_checkpoint.json` says `last_completed_iteration=235`; protected checkpoint `model_data/current_net_b8c128_iter235.pth.tar` (sha256 `b20d78c1...`).

---

## 1. Inventory

### Data / shards / manifests

| Item | Finding |
|---|---|
| `datasets/` | Empty (4.0K). No training shards, no `_shard_state.json`, no human/bot NPZ. Dataset removal was intentional. |
| `model_data/` | 545M: `current_net_b8c128_iter0,176,225..236`, `current_net_trained8_iter0..4`, `anchors/`, `forensic/`, `ablation/`, `quarantine/`. Only selfplay leftovers in quarantine. |
| `diagnostics/` | 133M of run/eval artifacts and manifests; these are **not** training-data manifests. |
| `evaluation/` | 336K: frozen suite/config code, mini opening suites, gate logs. |
| Existing human shards | None present. Loader expects `datasets/human_antichess_strict`; rows there would be tagged `lichess`, not `human`. |
| Existing bot shards | **None.** No bot directory, shard, or game manifest. |
| Existing source handling | `SOURCE_CODES`: selfplay=0, lichess=1, book=2, solved=3, legacy=4, opening_book=5, human=6, unknown=7, `lichess_bot=8`. `human`=6 and `lichess_bot`=8 are reserved/forward-compat; `lichess_bot` is not populated. |
| Reserved bot weights | `_source_weights("lichess_bot") = (lichess_policy_weight*1.5, lichess_value_weight*1.5, 0.0)` = `(0.75, 0.75, 0.0)` with current defaults. No per-account identity. |
| Importer metadata | `meta.json` per import: inputs/format/out/shard_size/source/filters/total_rows/per_file. No game-level IDs, ratings, clocks, termination, player provenance, or analysis fields. |
| Game-level split / dedup | **Absent.** No split by GameId; no cross-export dedup at game level. |
| Bot references in code | Only `_project_support/docs/DEVELOPMENT_PLAN.md` and a token CSV. No ingestion/eval code for the three accounts. |

### Existing loader / sampler / loss facts that constrain the plan

- External dirs loaded: `human_data_dir` as `lichess`, plus `book`, `solved`, `legacy`, `opening_book`. There is **no bot data dir** config.
- `_shard_state.json` governs a RAM-aware Lichess shard window (`max_lichess_shards_per_iter=80`, `max_external_positions=500000`), but only for the single `lichess` external pool.
- `SourceQuotaBatchSampler` keys pools by integer source label only. Float quota → `int(val*batch_size)`; leftover batch slots are filled from **any** pool. Quotas are therefore approximate minima, not exact per-batch targets. No sub-source/account quota.
- Per-row `policy_weights` / `value_weights` in a shard are authoritative. If present, source-level `_source_weights` are **not** multiplied in. This prevents double weighting but means changing config later silently does nothing to baked shard weights. Must choose one layer.
- `ChessLoss`: `total = mean(1.5*wp*policy_CE + 0.5*wv*WDL_CE + 0.2*wm*moves_left_SmoothL1)`. No per-source renormalization. Per-row suppression lowers both that source's share and total gradient magnitude.
- Value target: current scalar outcome → 3-class WDL with `>0.5` win, `<-0.5` loss, else draw. External `q_value` equals `value`; trainer blends them, so no separate bootstrapped Q signal for human/bot.
- Moves-left is a separate auxiliary head; default weight is 0 for human/external/lichess and 1.0 for selfplay. It must not be used as a policy/value reliability knob.
- Importer `game_to_rows` only emits `{state, move_index, value, source}`; no enriched metadata. `GameFilters(min_rating)` rejects if either Elo is missing/below threshold; that is not the requested average-rating rule.

### Bot account identity (Lichess API, exact canonical IDs)

| Display | Canonical id | Antichess games | Antichess rating | Notes |
|---|---|---|---:|---|
| VariantsBot | `variantsbot` | 6,982 | 3021 (rd 180, provisional) | BOT; Fairy-Stockfish variants; casual challenges allowed; 1+0..20+10 |
| ToromBot | `torombot` | 1,683 | 2975 (rd 72) | BOT; Fairy-/Stockfish via BotLi; all controls/variants |
| anti-bot | `anti-bot` | 65,446 | 2305 (rd 45) | BOT; human-like Antichess; levels -9..9; **exclude casual games** |

URLs: `https://lichess.org/@/VariantsBot`, `.../ToromBot`, `.../anti-bot`.

Sample PGN headers confirm: `GameId`, `White`, `Black`, `Result`, `WhiteElo`, `BlackElo`, `Variant=Antichess`, `TimeControl`, `Termination`, `WhiteTitle/BlackTitle`; clocks as `{ [%clk ...] }`. No `Status` or `PlyCount` header. Opponent may be human or another bot; trusted-bot side must be selected per game. Samples are in `/tmp/opencode/bot_samples` (not work dir).

Lichess export note: `/api/games/user/{id}` returns 404 HTML without a browser `User-Agent`; use `-A 'Mozilla/5.0' -H 'Accept: application/x-chess-pgn'`. Sample query used `?max=3&perfType=antichess&clocks=true&moves=true&opening=false&tags=true`; anti-bot additionally `rated=true`.

---

## 2. Admission and provenance rules

### Human games

Admit only if all hold:

1. `Variant == Antichess` (or replay succeeds on `AntichessBoard`; reject standard-chess files).
2. Both player ratings known and `(WhiteElo + BlackElo)/2 >= 1500`. Missing rating → quarantine, not silent reject. Provisional rating → admit with `provisional=true` flag and a sensitivity run; do not drop silently.
3. Time control parsed; exclude hyperbullet/ultrabullet. Operational rule: `initial_seconds < 30` or Lichess speed category `ultrabullet` → exclude. Missing/unparseable `TimeControl` → quarantine.
4. Result is `1-0`/`0-1`/`1/2-1/2`; reject `*`, aborted/no-start, unknown termination.
5. Preserve `GameId`, both usernames, ratings + `provisional`, `TimeControl`, derived speed, `Termination`, clocks, `UTCDate/UTCTime`, analysis coverage, and PGN source/export batch.

Per-move rating is the **mover's** rating, not the game average. A below-1500 mover in an otherwise eligible game is explicitly handled:

- initial candidate factor `0.25` for `<1500` (sensitivity: `0.0`, `0.15`, `0.25`); never silently drop the row.
- `1500–1999: 0.50`, `2000–2199: 0.75`, `2200+: 1.00`.
- missing mover rating → row quarantined for this pass; no guessed rating.

### Trusted bot games

- Accounts exactly `variantsbot`, `torombot`, `anti-bot`.
- anti-bot: `rated=true` only. Casual anti-bot games are excluded before position extraction.
- For VariantsBot/ToromBot, casual games may be retained but tagged `event_type=rated|casual`; the policy is re-evaluated after inventory.
- Select the trusted side by `White`/`Black` canonical username. Emit **only the trusted side's moves** as trusted-bot rows by default. Opponent moves are a separate provenance class:
  - human opponent → may enter ordinary-human pool only if it passes human admission, tagged `opponent_of_trusted_bot=true` and `game_id` linked.
  - untrusted bot opponent → exclude from trusted policy; do not relabel as human.
- Bot-vs-bot with both accounts trusted: both sides can be trusted, but emit separate rows keyed by account and avoid correlating identical game outcomes as independent value samples (game-level grouping).
- Every bot row must carry `bot_account` and `game_id` in the manifest/sidecar; do not collapse all bots into one anonymous `lichess_bot` bucket.

### Shared game rules

- One game-level record before any position extraction. One split assignment per `GameId` (hash), shared by all positions and both colors.
- Deduplicate exact `GameId` across archive/user exports; if duplicates differ, prefer the version with clocks + analysis and log the conflict.
- Do not train on any game whose positions overlap the frozen eval suites.

---

## 3. Targets and loss specification

### Targets

| Head | Target |
|---|---|
| Policy | One-hot **played legal move** under Antichess rules. Trusted-bot rows: trusted side's move. Human rows: human's move. No invented MultiPV distribution. |
| Value | Final game result from side-to-move perspective, `+1/-1/0`; current 3-class WDL conversion. No standard-chess score→WDL conversion. |
| Q | For human/bot, `q_value = value`; no bootstrapped Q target. Keep existing q blend but it is not independent evidence. |
| Moves-left | Remaining plies/full moves from that position. External/human/bot rows: `NaN`/weight 0 in the first adaptation. If enabled later, separate head, separate sweep; never changes policy/value weights. |
| Auxiliary | No new heads; architecture unchanged. |

### Loss and weights

Existing form (unchanged unless separately approved):

```
L = mean_i [1.5 * wp_i * CE_policy_i
          + 0.5 * wv_i * CE_WDL_i
          + 0.2 * wm_i * SmoothL1_moves_left_i]
```

Proposed candidate weight decomposition (all configurable; not production):

```
wp_i = base_policy[group] * quality_policy_i
wv_i = base_value[group]  * reliability_value_i
wm_i = 0 for human/bot (initially)
```

`quality_policy_i` for human:
```
rating_factor(mover)
* length_factor(full_moves)
* speed_factor(tc)
* analysis_factor(row)          # optional, only after provenance audit
* game_exposure_factor          # cap / sqrt normalization, see §4
```
`quality_policy_i` for trusted bot:
```
account_factor(account) * game_exposure_factor
```
Do **not** apply human rating/length/speed factors to bot rows.

`reliability_value_i`:
```
1.00  Termination=Normal, clocks consistent, result valid
0.50  Termination=Time forfeit (flag; sensitivity 0.25/0.50)
0.00  Aborted/NoStart/unknown/*, or missing result
```
No rating/length multiplication for value; that avoids double weighting of the same quality signal.

Candidate base coefficients (relative to trusted-bot reference = 1.0):

| Group | base_policy | base_value |
|---|---:|---:|
| selfplay/replay | 1.00 | 1.00 |
| trusted bot — VariantsBot | 1.00 | 1.00 |
| trusted bot — ToromBot | 1.00 | 1.00 |
| trusted bot — anti-bot | 0.80 | 1.00 |
| ordinary human | 0.50 | **0.02 / 0.035 / 0.05** sweep |

Human policy factors (proposed priors, unvalidated):

| Factor | Value |
|---|---:|
| mover rating `<1500` | 0.25 (sensitivity 0/0.15/0.25) |
| `1500–1999` | 0.50 |
| `2000–2199` | 0.75 |
| `2200+` | 1.00 |
| full moves `<25` | 0.40 |
| `25–<50` | 1.10 |
| `>=50` | 1.00 |
| bullet | 0.70 |
| blitz | 1.00 |
| rapid/classical/correspondence | **pending inventory; quarantine/separate, not default 1.0** |

Speed classification uses Lichess-style estimated seconds (`base + 40*increment`), not the raw string. Hyperbullet excluded before weighting.

### Normalization audit

Current loss uses a plain batch mean. Therefore:

```
policy gradient share_s = q_s * mean(wp | s) / sum_j q_j * mean(wp | j)
value  gradient share_s = q_s * mean(wv | s) / sum_j q_j * mean(wv | j)
```

where `q_s` is the realized sampling fraction. This is conditional on batches containing each source. No per-source renormalization is performed, so suppression is **not** canceled. But total gradient magnitude falls when weights are small.

Rules for the experiment:

1. Keep per-source suppression; never divide by a per-source weight sum.
2. Log `mean(wp)`, `mean(wv)`, realized `q_s`, per-source policy/value components, and shared-trunk/head gradient norms each N steps.
3. Either (a) keep the current unnormalized mean and report the lower gradient scale, or (b) apply one **global** scalar calibration per head so `mean(w)=1`; this preserves relative suppression. Do not do both silently.
4. Verify with a fixed audit batch that human value share is ~1% and nonzero, and that policy/value head shares match the table, not just the nominal coefficient.

### Analyzed human positions

- Audit Lichess analysis provenance before any use: PGN `%eval` presence, engine/version if exposed, depth, MultiPV, score perspective, coverage per game, whether server analysis is from Lichess or a user engine.
- Do not equate “has analysis” with quality.
- Default: analysis used **only** as an optional move-quality factor on human policy. It is not a teacher policy/value target.
- If a verified engine policy distribution is ever used, it needs a separate approval, perspective conversion, legal-mass checks, and calibration against Antichess outcomes.
- Do not apply standard-chess centipawn→WDL mappings. Terminal result remains the value target.

---

## 4. Sampling quotas, long games, and accounting

Quotas are **row-sampling** decisions, separate from loss weights.

Candidate adaptation mix (arm C; configurable):

| Group | quota | notes |
|---|---:|---|
| selfplay/replay | 0.45 | unchanged production source |
| trusted bot | 0.30 | account subquota: anti-bot 0.15, VariantsBot 0.08, ToromBot 0.07 |
| ordinary human | 0.25 | per-example quality factors handle rating/speed/length |

Arm B (simple baseline) uses the same pools but uniform per-example weights and the realized natural/capped mix; record its realized mix. Arm A is unchanged checkpoint, zero updates.

Implementation requirements:

- Exact target quotas per batch; if a pool is exhausted, fall back only to selfplay and log `requested` vs `realized`. Current sampler’s “fill from any pool” must not be reported as an exact quota.
- Group by account, not just `lichess_bot`; otherwise the three bot accounts cannot be audited or quota-controlled.
- Cap positions per game (e.g. 60) and sample games before positions. Add optional per-game `1/sqrt(n_positions)` normalization so long games do not dominate. Record both `rows` and `game_equivalent` exposure.
- Do not sample positions uniformly across the whole shard; that overrepresents long games.
- Report per source/account: rows/epoch, `q_s`, mean policy weight, mean value weight, product, policy share, value share, unique games, and termination/rating/speed strata.

Worked example (hypothetical means, to show the arithmetic):

- `q = {selfplay .45, bot .30, human .25}`
- `mean wp = {1.00, .95, .275}` → products `.45, .285, .0688` → shares **56.0% / 35.5% / 8.6%**
- `mean wv = {1.00, .95, .035}` → products `.45, .285, .00875` → shares **60.5% / 38.3% / 1.2%**

So human value is small but nonzero; the nominal 0.035 is not the effective share because quota and mean weights multiply.

---

## 5. Data engineering / split / leakage checks

1. **Manifest first** (per account/dir):
   - `game_id`, `site_url`, `export_batch`, `account`, `trusted_side`, `opponent`, `opponent_type` (human/trusted_bot/untrusted_bot), `event_type`, `variant`, `result`, `termination`, `time_control`, `speed`, `utc_date/time`, both ratings + provisional flags, clocks coverage, analysis coverage, ply count, row count, split, dedup status, filter decisions.
2. **Game-level split before extraction**. Hash `GameId` (or a canonical composite if missing) into train/val/test; all positions from one game share the split. Freeze split file and hash it.
3. **Deduplicate** exact `GameId` across archive/user exports; log near-duplicates by `(White, Black, UTCDate, UTCTime, Result, moves hash)`.
4. **Position recurrence audit**: key FEN fields 1–4; add halfmove clock for clock-sensitive; add repetition history separately. Count repeated states across games/accounts; cap repeated opening positions per game/source. Do not globally delete recurring positions if their policy targets differ.
5. **Eval overlap**: extend `benchmark_search_quality.leakage_check` to scan the new human/bot dirs, not only `datasets/iter*`; check `search_quality_suite.json`, `evaluation/openings/mini_suite*.fen`, holdout, solved_val, and book positions. Current tool would miss bot/human shards.
6. **Generalization checks**: hold out whole games and, where possible, whole players/time windows. For human: rating band × speed. For bots: account × opponent type × time control. Do not split positions randomly.
7. **Train/eval boundary**: `solved`, `solved_val`, `holdout`, `watkins/book_positions` remain eval-only. No oracle/book ingestion.

---

## 6. Diagnostics and evaluation inventory (present)

### Present tools (repo `tools/`)

- Data/loader: `data_window_report.py`, `replay_exposure_report.py`, `replay_horizon_report.py`, `replay_capacity_preflight.py`.
- Training/diagnostics: `generate_diagnostics.py`, `audit.py`, `audit_evaluator.py`, `quality_gate_report.py`, `reliability.py`, `error_slices.py`, `weight_symmetry.py`, `loss_parity.py`, `tiny_overfit.py`, `architecture_report.py`, `activation_probe.py`, `p4_c20_causal_diagnosis.py`.
- Frozen eval: `benchmark_search_quality.py`, `screen_eval_suite.py`, `make_holdout.py`, `validate_book.py`, `watkins_book.py`.
- Lineage/integrity: `checkpoint_util.py`, `trace_lineage.py`, `make_anchor.py`, `finalize_experiment.py`.
- Experiment harness: `run_positions_ab.py`, `run_positions_ab_eval.py`, `ablate_mixtures.py`, `run_sample40_continuation.py`, `build_continuation_report.py`, `write_continuation_reports.py`.

### Gaps

- No dedicated bot-source evaluator, no per-account holdout, no human-by-rating/speed evaluator.
- `evaluation/metrics.py` holdout `by_source` only understands `selfplay`/`lichess`; value slicing uses `lichess` only.
- `leakage_check` only scans `datasets/iter*`.
- No game-level manifest/split, no anti-bot casual filter, no sub-source quota.
- No proven analysis-provenance loader.

### Frozen evaluation assets

- `search_quality_suite.json`: 120 positions (71 `policy_distribution`, 49 `decision_critical`); suite hash `09b12c149326ce7c`; reference `model_data/current_net_b8c128_iter23.pth.tar` hash `d1bd3e4e...`; reference reads 800 / sample reads 200; reference engine `legacy_mcts_v1`; filters `h_min=0.9, delta_max=0.25, eps=0.1, nonterminal, min_legal_moves=2, no_self_repetition, reachable`.
- `evaluation/openings/mini_suite.fen` (3594B) and `mini_suite_v1.fen` (1535B); config `num_games=200`, `reads=400`, `max_fullmoves=120`, `promotion_score=0.55`, SPRT + endgame validation + shadow promotion.
- `diagnostics/continuation_thresholds.json` search-quality thresholds: `action_regret 0.1 lower`, `legal_policy_mass 0.05 higher`, `policy_ce 0.5 lower`, `policy_kl 0.3 lower`, `top1/top5_overlap 0.1 higher`, `value_error 0.121776 lower`; book thresholds `value_accuracy 0.05`, `win_move_top5 0.05`; holdout thresholds unavailable (insufficient historical coverage).
- `diagnostics/eval_pool.jsonl` and `eval_suite_screen.jsonl`: 320 rows each; generated by `screen_eval_suite.py`; source selfplay/race mix.

---

## 7. Proposed short adaptation experiment (unexecuted)

Preconditions: manifest + split frozen; human/bot filters audited; eval overlap zero; bot account identity verified; no production pointer changes.

### Arms (same base checkpoint iter235)

| Arm | Data/weights | Updates |
|---|---|---|
| A | unchanged checkpoint; no optimizer steps | 0 |
| B | simple pooled data; uniform per-example weights; frozen simple quota/cap | fixed N |
| C | same rows/pools; per-source quotas + candidate quality weights + short curriculum | same N, same rows seen, same seed/schedule |

Optional attribution arms (not promotion): bot-only, human-only, human-value coefficient 0.02 vs 0.05.

### Matching

- Same optimizer, LR schedule, warmup, weight decay, batch size 256, number of optimizer steps, rows seen, and seeds across B/C.
- Pre-register adaptation LR (small preflight sweep, e.g. `1e-4/2e-4/5e-4`, then freeze). Do not reuse production 0.002 blindly.
- Fixed data exposure by source as well as total; cap all arms at the smallest available pool.
- Evaluation reads/suites fixed; no checkpoint selection on the eval suite.

### Metrics

- Human policy: CE, top-1, top-5, KL, legal mass, by rating band and speed; held-out games only.
- Trusted-bot policy: per account, opponent type, time control; move-match/top-1/CE.
- Value: Brier, sign accuracy, calibration/ECE, by source/termination/rating; report coverage.
- Behavior/class: policy entropy, legal mass, action regret, top-k overlap, self-play legality/termination mix.
- Frozen suites: `search_quality_suite` (all thresholds), `mini_suite` paired games, solved_val endgame, frozen holdout, anchor/SPRT. Human imitation gain alone is **not** a promotion criterion.
- Gradient audit: per-source policy/value components, shared-trunk vs head norms, human value share nonzero (~1%), no double weighting.

### Promotion rule

Promote only if: frozen search/self-play non-inferiority within pre-registered thresholds; bot policy improves vs B with paired uncertainty; value reliability not worse; no class/legality collapse; human gains secondary. Otherwise keep iter235 and report.

### Stop/guardrails

- Non-finite gradients or legal mass <0.99 → stop.
- Any eval-suite overlap → stop and rebuild split.
- Any production pointer/data write → outside this plan; requires separate approval.

---

## 8. Immediate next steps (no training)

1. Approve candidate weight table and the below-1500/missing/provisional policy.
2. Add a game-level manifest/import schema (extra columns or sidecar) and per-account source grouping; do not bake final weights into shards until the layer is chosen.
3. Download only metadata/inventory for the three accounts; then approved shard export with anti-bot `rated=true`.
4. Implement/extend: exact quota sampler, per-account masks, game-level split, leakage check for new dirs, bot/human holdout metrics.
5. Audit analysis coverage/provenance and termination/timeout distributions before setting value weights.
6. Run the three-arm experiment only after separate approval.
