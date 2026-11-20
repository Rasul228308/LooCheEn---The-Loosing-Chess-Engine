# Lichess monthly dump acquisition plan

Status: **P1 analysis complete; P2/P3 proposed, not approved**. The 2026-10
file was downloaded once under the approved P1 bound (90.5 MB, SHA-256
`181465b6bd08c9360d2027786650cf5e8e07696e002dad52dbbec90e12bd20b9`) and fully
parsed. An earlier 8 MiB HTTP range prefix was used for header and move-text
inspection. No training, smoke run, further download, or production change.

## 1. Sample inspection (2026-10)

Source: `https://database.lichess.org/antichess/lichess_db_antichess_rated_2026-10.pgn.zst`

- Range read: bytes 0-8,388,607 (8 MiB of 90.5 MB compressed).
- Decompressed: 69,335,358 characters, 38,565 complete games.
- Last game in the prefix is truncated and is excluded.

| Item | Result |
|---|---|
| `WhiteElo` / `BlackElo` | 38,565 / 38,565 (100%) |
| `TimeControl` | 38,565 (100%) |
| `Termination` | 38,565 (100%) |
| `Variant` | 38,565 `Antichess` (100%) |
| Game ID in `Site` | 38,565 `https://lichess.org/game/<8-char>` (100%) |
| `WhiteTitle` / `BlackTitle` | 208 / 209 present; 164 games involve a BOT, 136 bot-vs-bot |
| Clock comments | 38,271 games (99.2%) |
| Eval comments | 4,451 games (11.5%) |
| Average movetext | 1,795 characters/game |
| Termination mix | Normal 30,814; Time forfeit 7,263; Abandoned 481; other 7 |

Move text is standard SAN with `[%clk h:mm:ss]` comments. No GameId header is
needed; the `Site` tag supplies it.

## 2. Admission funnel

Rules (reconciled): variant Antichess; official estimated-duration speed;
bullet/blitz admitted; both ratings present; average rating >= 1500;
termination not Abandoned; usable result; bot-vs-bot excluded; human-vs-bot
admitted with human-mover rows only and value reliability 0.5.

- Sample games: 38,565.
- Admitted under the older all-BOT-excluded rule: 29,539 (76.6%). The
  reconciled rule also admits the 28 human-vs-bot games, so the sample value
  is about 29,567. The full month is authoritative: 314,739 accepted (75.060%).
- Rejected: 7,747 below 1500; 2,832 rapid; 150 classical; 164 BOT-involved,
  of which 136 bot-vs-bot and 28 human-vs-bot.

| Band (game average) | All games | Admitted | Admitted share |
|---|---|---|---|
| 1500-1999 | 19,649 | 18,537 | 62.7% |
| 2000-2199 | 7,881 | 7,851 | 26.6% |
| 2200+ | 3,288 | 3,151 | 10.7% |
| <1500 | 7,747 | 0 | 0% |

| Speed | All games | Admitted |
|---|---|---|
| Bullet | 21,141 | 19,071 |
| Blitz | 14,442 | 10,468 |
| Rapid | 2,832 | 0 |
| Classical | 150 | 0 |

The API tranche has only 1,194 / 22,846 games (5.2%) in 1500-1999 by game
average. The dump sample has 62.7% of admitted games there, so the lower band
is far better covered.

## 3. Bounded plan

Official monthly totals below are from the database listing, not extrapolated
from the sample. P1 was downloaded and fully parsed: observed admission is
0.75060 (314,739 / 419,316), below both the 0.766 prefix estimate and the
earlier 0.75465 figure that still counted Abandoned games. P2/P3 remain
sample-based estimates.

| Tier | Months | Compressed | Raw games | Expected admitted |
|---|---|---|---|---|
| P1 pilot | 2026-10 | 90.5 MB | 419,316 | 314,739 observed |
| P2 | 2026-08..10 | 270.2 MB | 1,249,808 | ~943,200 |
| P3 | 2025-11..2026-10 | 1,020.2 MB | 4,737,025 | ~3,574,800 |

Proposed hard caps:

| Tier | Max games | Max positions | Max compressed bytes | Expected after 3% dedupe |
|---|---|---|---|---|
| P1 | 100,000 | 6,000,000 | 128 MiB | 293,228 eligible after API exclusion; 99,969 selected |
| P2 | 250,000 | 15,000,000 | 384 MiB | ~242,500 games |
| P3 | 600,000 | 36,000,000 | 1.25 GiB | ~582,000 games |

Rules: one HTTPS request at a time; verify SHA-256 against a locally stored
listing before parsing; keep the `.pgn.zst` file; never re-download a verified
file; stop on HTTP 429 for at least 60 s. Position cap per game stays 120.

## 4. Dedupe

- Key: 8-character game ID from `Site`.
- Full 2026-10 month: 15,187 / 314,739 admitted games matched the API set
  (4.83%); 12,024 month games involve API accounts. Excluding both leaves
  293,228 eligible games. Use measured overlap for P1, 3% only for P2/P3.
- Duplicate games within and across monthly dumps are dropped by first
  occurrence after sorting by month and game ID.

## 5. Account holdout

Proposed stable rule, salt `heldout-account-v2-20261120`:

```
bucket = first 8 hex digits of sha256("<salt>:" + casefold(username)) mod 20
held_out = bucket == 0
```

- Holds out ~5% of accounts.
- A game is account-validation if **either** player is held out (union rule).
- Both-held-out games stay in account-validation; they are not training rows.
- On v2: 104 / 2,099 mover accounts held out; 1,895 / 22,846 games (8.3%) and
  94,888 / 1,154,254 rows become account-validation.
- On the 2026-10 sample: 146 / 3,502 admitted mover accounts held out;
  2,952 / 29,539 admitted games (10.0%) become account-validation.
- The 50 API accounts are a separate external check. Their games are excluded
  from dump training even when the account bucket is not held out.
- This rule is not applied to v2 without approval; the existing
  `heldout_account_v1_20261102.json` manifest remains unchanged.

Distinct mover accounts: 3,502 in the admitted sample; 2,099 in v2. Full-corpus
distinct-account count requires a complete scan, not a sample estimate.

## 6. Split ratios

Within games where neither player is held out, keep the existing 85/15
game-level train/validation split. Account-validation remains separate and
evaluation-only.

Measured P1 outcome: 99,969 selected games -> 91,300 neither-held-out (T_train);
82 of those have zero plies and write no rows. Written: 77,676 train / 13,549
game-validation, plus 8,540 account-validation games and 122 both-held-out
games. The both-held-out slice is strict evaluation only.

## 6a. P1 built result

The approved Option B build wrote four gzip row files from the one downloaded
month. Rows store `move_uci`; the loader encodes the action. Exact frozen-eval
input keys were removed from train.

| File | Games | Rows |
|---|---:|---:|
| `train.jsonl.gz` | 77,676 | 3,866,847 |
| `validation.jsonl.gz` | 13,549 | 680,951 |
| `account_validation.jsonl.gz` | 8,540 | 410,311 |
| `both_heldout.jsonl.gz` | 122 | 6,121 |
| Total | 99,887 | 4,964,230 |

- Selected 99,969; 82 selected games have zero plies, so they write no rows.
- Frozen post-filter removed 24,627 train rows across 24,054 games (9 exact
  keys). Train hash `1936376385e5d85a9244587ae4ce23053a2e5191a699ba363d56bc71999439db`.
- Distinct mover accounts 9,103; distinct accounts including opponents 9,116.
- Held-out movers 453 (5.0%). V1 8,540 games with exactly one held-out player;
  V2 122 games with both held out.
- Mean policy weight 0.4241 train, 0.4257 validation; mean value reliability
  0.8897 train, 0.8916 validation. Train value weights: 3,014,131 at 1.0 and
  852,716 at 0.5.

## 7. Approval gates

Not started without explicit approval:

1. P2/P3 month choice and caps. P1 is downloaded and built; P1 cap/selection
   values are recorded as executed.
2. Account-holdout rule adoption.
3. Any further month download. The P1 month is already local.
4. Training, smoke, or production-pointer changes.
