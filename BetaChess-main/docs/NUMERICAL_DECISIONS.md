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
| Oracle value `lambda_o` | 0.10 | `actual_loss.py`, audit | proposed | agent-selected smoke value | sweep 0.05/0.10/0.20 only in smoke |
| Oracle row quota | 10% / max 25 per 256 | audit contract | proposed | agent-derived from safe bound | 25/256 = 9.765625% |
| Oracle family caps | 8 rows/family/batch, 20%/1024-batch window, min 5 families | audit contract | proposed | agent feasibility rule | multi-family mode only |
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
| Epochs | 6 -> 1 | `config.py` / user requirement | proposed | user instruction | one epoch per iteration |
| Adaptation LR | 0.002 -> 0.0003 | `optimizer_plan.json` | proposed | agent-chosen conservative 15%; 0.002 not assumed safe | smoke-only sweep 1e-4/3e-4/1e-3 |
| Scheduler | cosine + 5 warmup -> constant | `optimizer_plan.json` | proposed | one-epoch math | first/last LR 3e-4 |
| Weight decay / clip / amsgrad | 0.01 / 1.0 / false | `optimizer_plan.json` | proposed | inherited/agent | no run |
| Optimizer state | restore? -> reset | `optimizer_plan.json` | proposed | checkpoint has no optimizer state | no migration |
| Smoke bounds | 8 batches / 2,048 rows / <120 s | `preflight_smoke.py` | proposed, not executed | agent-chosen | no save, disposable |
| Diagnostics windows | early/middle/late at 1/234/469 | `diagnostics_orchestrator.py` owner | stub | concurrent owner; not wired | no live telemetry |
| Probe/sample sizes | 2,000 rows; 5,000 ms budget | diagnostics scripts | implemented/partial | agent/infra | no live claims |

## Unsupported / unknown history

- Per-game cap 120, 85/15 split, 0.80/0.20 fresh/replay, `lambda_h` values,
  `lambda_o=0.10`, 10% oracle quota, 3e-4 LR, 8-batch smoke: these are
  **agent-origin proposals**, not user-approved values. They remain pending.
- The prior `<60 s` initial-clock filter is **superseded** by the Lichess
  estimated-duration rule. Its rejection counts are historical, not current.
- The prior 9,296-row king-promotion exclusion is **superseded** by the
  distinct K/Q action mapping; rebuild derived data from raw/v2 inputs.
- `bounded_inputs_v2`, `READINESS_V3`, and the v3 manifests record the current
  effective values. Old v1/v2 files are preserved as history.
- Unknown provenance is marked unknown; no approval is inferred from silence.
