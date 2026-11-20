# 2026-10 Antichess monthly dump: full-month analysis

Status: analysis plus P1 Option B row build. One approved P1 download. No
training, smoke, further download, or production change.

## File identity

- Path: `datasets/human_antichess_preflight/monthly/2026-10/lichess_db_antichess_rated_2026-10.pgn.zst`
- Bytes: 90,524,336 (86.3 MiB / 90.5 MB decimal).
- SHA-256: `181465b6bd08c9360d2027786650cf5e8e07696e002dad52dbbec90e12bd20b9`.
- No published checksum: `.sha256` and `.sha256sum` both returned HTTP 404.
  Integrity check: full zstd decode produced 419,316 games with 0 parse errors.
- Per-game metadata: `monthly/2026-10/games_meta.jsonl`, 90,148,813 bytes.

## 1. Ordering

- First UTC: `2026.10.01T00:11:27`. Last UTC: `2026.10.31T23:59:56`.
- Strict UTC inversions: 5,573 / 419,316 = 1.33%. The file is roughly
  chronological, not perfectly sorted.
- Prefix slice (38,565 games): admitted 29,539, rate 0.76595.
- Full month before the Abandoned fix: 316,437, rate 0.75465.
- Reconciled admission: 314,739 accepted, rate 0.75060. See section 2.
- Prefix overstates admission by 1.13 pp.
- Prefix bands: 1500-1999 71.04%, 2000-2199 20.44%, 2200+ 8.53%.
- Full month bands: 1500-1999 73.02%, 2000-2199 19.85%, 2200+ 7.13%.
- Full month is +1.98 pp in 1500-1999 and -1.40 pp in 2200+ versus prefix.
- Decile admission range 72.64%-76.66%; 1500-1999 share 71.5%-73.9%.
  Prefix bias is real but small.

## 2. Admission waterfall

Exclusive order; each game counted once. Rejected total 25.647%, not the
prefix's 23.4%.

| Step | Games | Share |
|---|---:|---:|
| Accepted (reconciled) | 314,739 | 75.060% |
| Rating <1500 | 65,551 | 15.633% |
| Speed excluded (ultra/rapid/classical) | 32,811 | 7.825% |
| Abandoned | 4,696 | 1.120% |
| Bot-vs-bot | 1,518 | 0.362% |
| Unusable result (`*`) | 1 | 0.0002% |
| Invalid variant / TC / missing rating | 0 | 0% |

Human-vs-bot is not a rejection in the reconciled rule. Those 2,967 games are
accepted with human-mover rows only and value reliability 0.5. The earlier
311,773 figure excluded them; the earlier 316,437 figure counted 4,664
Abandoned games. One definition now controls: Abandoned excluded, usable
result required, human-vs-bot accepted.

Overlapping independent counts: rating <1500 85,467; abandoned 6,600;
speed excluded 32,811; bot-vs-bot 1,833; human-vs-bot 3,429.

Speed totals: bullet 224,781; blitz 161,724; rapid 30,634; classical 2,177.

Terminations: Normal 336,750; Time forfeit 75,866; Abandoned 6,600;
Insufficient material 74; Rules infraction 24; Unterminated 2.

### Sample's 7 unusual terminations

| Game ID | Termination |
|---|---|
| `biXZiBXn` | Insufficient material |
| `PQF6salI` | Insufficient material |
| `QUraUw0w` | Insufficient material |
| `RzW20d6D` | Insufficient material |
| `btJ05GfS` | Rules infraction |
| `GIOi4ajp` | Insufficient material |
| `knagUXNW` | Insufficient material |

Full month has 100 unusual terminations, not 7: 74 Insufficient material,
24 Rules infraction, 2 Unterminated. Full list in
`docs/reports/monthly_analysis_2026-10.json`.

## 3. API overlap

- Month unique game IDs: 419,316; duplicate IDs inside month: 0.
- API set: 22,846.
- API IDs found in month: 15,187 (66.5% of API set).
- Month IDs in API set: 15,187 = 4.83% of the 314,739 accepted month IDs.
- Month games involving API accounts: 12,024 total; after admission the
  combined exclusion removes 21,511 games.
- Excluding API IDs and any API-account game: 314,739 -> 293,228 eligible.
  Eligible bands: 1500-1999 203,232; 2000-2199 76,320; 2200+ 13,676.
  Eligible accounts: 16,582 in the earlier overlapping count; 9,131 accounts
  remain in the selected 99,969 games.

## 4. Seeded selection

Selection hash: `sha256("dump-select-v1-20261120:" + game_id)`, first 8 bytes
interpreted big-endian; rank ascending. Never first N by file order. This makes
selection independent of the 1.33% ordering defects and of month position.

The planning comparison used 100,000 games after API exclusion. The approved
Option B build uses the full feasible 2200+ pool, so it selects 99,969.

## 5. Cap options

### Option A: natural mix

- Games 100,000; rows 4,842,096; policy weight 1,841,698.5.
- Game bands: 1500-1999 69,187 games / 3,261,118 rows; 2000-2199 26,062 /
  1,325,770; 2200+ 4,751 / 255,208.

| Mover band | Row share | Weighted share |
|---|---:|---:|
| <1500 | 4.40% | 1.65% |
| 1500-1999 | 60.08% | 52.46% |
| 2000-2199 | 26.87% | 32.23% |
| 2200+ | 8.64% | 13.66% |

- Accounts 10,548; share with any mover <1500: 31.3%.
- Split: T_train 91,549 / V1_one 8,297 / V2_both 154.
- Train-only: 91,549 games / 4,431,773 rows / weight 1,688,073.5.

### Option B: rating-stratified (selected)

Targets after API exclusion: 1500-1999 50,000; 2000-2199 36,293; 2200+ 13,707.
Actual 2200+ pool is 13,676, so the selected total is 99,969.

- Games 99,969; rows before bot-row exclusion about 5,009,434; projected policy
  weight 2,050,178.2 at 100,000 games. Build report has measured values.
- Game rows: 1500-1999 2,358,293; 2000-2199 1,848,165; 2200+ 736,208.

| Mover band | Row share | Weighted share |
|---|---:|---:|
| <1500 | 3.11% | 1.07% |
| 1500-1999 | 46.12% | 36.72% |
| 2000-2199 | 33.60% | 37.08% |
| 2200+ | 17.17% | 25.13% |

- Accounts 9,209; share with any mover <1500: 29.7%.
- Classes: T_train 91,300 / V1_one 8,547 / V2_both 122.
- T_train game split 85/15: train 77,739 / validation 13,561.
- Selected speed: bullet 67,565 / blitz 32,404; human-vs-bot 771 games.

Option B gives 11.5% more rows and 11.3% more policy weight, doubles the 2200+
weighted share, and slightly lowers the under-1500 mover share.

## 6. API games in training?

Recommendation: **do not join API games to training**. Keep all 22,846 API
games and all 50 API accounts as the external account-held-out check. Joining
them would destroy the only independent evaluation set and leak top-50 account
selection into training. Dedupe should exclude the 15,187 overlapping IDs and
all 12,024 API-account games. This is a proposal, not a decision.

## 7. Both-held-out rule

Precedence is exclusive, highest first:

1. `X_api`: any API game ID or API-account player -> external eval, never train.
2. `V2_both`: both players held out -> strict both-unseen eval slice.
3. `V1_one`: exactly one player held out -> account-validation.
4. `T_train`: neither player held out -> training pool.

`V2_both` is never training and is reported separately from `V1_one`; do not
pool the two into one primary metric. Eligible counts: T 269,744, V1 24,618,
V2 477 (after API exclusion).

## 8. P1 built result

The approved Option B selection built 99,887 games / 4,964,230 rows from the
one local month. All 82 selected-but-unwritten games have zero plies.

| Split | Games | Rows | Meaning |
|---|---:|---:|---|
| train | 77,676 | 3,866,847 | no held-out player |
| validation | 13,549 | 680,951 | game-level holdout, no held-out player |
| account_validation | 8,540 | 410,311 | exactly one held-out player |
| both_heldout | 122 | 6,121 | both players held out; strict eval |

- Frozen post-filter: 24,627 train rows across 24,054 games removed; train sha256
  `1936376385e5d85a9244587ae4ce23053a2e5191a699ba363d56bc71999439db`.
- Integrity: duplicate row IDs 0, cross-split games 0, API overlap 0, bot movers
  0, illegal sampled moves 0.
- Mean policy weight 0.4241 train / 0.4257 validation; mean value reliability
  0.8897 / 0.8916. Train reliability: 3,014,131 rows at 1.0, 852,716 at 0.5.
- Distinct mover accounts 9,103; 453 held out (5.0%). The API set stays external:
  it is not joined to these rows.

## 9. Prepared-output disk bound

Proposed hard bound, checked before extraction:

| Artifact | Cap |
|---|---:|
| Raw `.pgn.zst` | 128 MiB |
| Extracted `.pgn` | 1.0 GiB |
| Metadata + prepared JSONL.gz | 1.5 GiB |
| Reports/manifests | 64 MiB |
| Total working set | 2.6875 GiB |

Current: raw 90,524,336 B; metadata 90,148,813 B. No extracted PGN written.
Prepared row files are capped at 1.5 GiB compressed. The earlier 2.75 GiB
total double-counted the 64 MiB report cap.
