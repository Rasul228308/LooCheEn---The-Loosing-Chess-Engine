# Full run 5 proposal (gate only, not approved)

Date: 2026-11-25. Status: proposal. No training was run, no checkpoint was
written, and no promotion or pointer change was made.

Base: `model_data/full4_iter1.pth.tar` (sha256
`f0f958a1bcd0115ffb352750fd7b6f260c096905e993c06edd1e9e9aea502721`,
11,051,475 bytes) plus its optimizer sidecar
`model_data/full4_iter1.pth.tar.resume.pt` (sha256 prefix `e375d904`,
`optimizer_steps` 52,000).

## Data

New top strata, built 2026-11-25 with header-first parsing, casefold account
matching, the 50-account top set, `--drop-frozen-eval`, and the regular P1
selection as the disjointness source. All seven pools passed the integrity
gate with zero game-id overlap against every regular and top pool.

| month | games | rows | top-mover rows |
|---|---:|---:|---:|
| 2025-12 | 28,305 | 1,411,804 | 760,984 |
| 2026-01 | 29,201 | 1,447,890 | 793,074 |
| 2026-02 | 23,900 | 1,189,718 | 664,090 |
| 2026-03 | 26,559 | 1,330,531 | 718,038 |
| 2026-04 | 25,105 | 1,261,194 | 680,265 |
| 2026-05 | 29,969 | 1,515,224 | 852,395 |
| 2026-06 | 30,619 | 1,570,526 | 904,593 |
| **total** | **193,658** | **9,726,887** | **5,373,439** |

Above-cap stratum, counted only (not built): games above the per-band caps in
the 2000-2199 band, all 12 months, excluding the top accounts, bots, API gids
and held-out rows. The 2200+ band has zero above-cap games in every month:
after the 50 top/API accounts are removed, the eligible 2200+ pool no longer
exceeds the 13,707-game cap. All rows below are 2000-2199.

| month | raw above cap | held-out dropped | kept games | rows | GB (shard est.) |
|---|---:|---:|---:|---:|---:|
| 2025-11 | 29,407 | 1,920 | 27,487 | 1,416,475 | 1.602 |
| 2025-12 | 35,890 | 2,431 | 33,459 | 1,714,766 | 1.939 |
| 2026-01 | 32,835 | 1,685 | 31,150 | 1,602,967 | 1.813 |
| 2026-02 | 29,473 | 1,899 | 27,574 | 1,422,046 | 1.608 |
| 2026-03 | 32,042 | 2,268 | 29,774 | 1,536,855 | 1.738 |
| 2026-04 | 30,873 | 1,925 | 28,948 | 1,482,380 | 1.677 |
| 2026-05 | 36,890 | 2,619 | 34,271 | 1,771,486 | 2.004 |
| 2026-06 | 35,428 | 2,108 | 33,320 | 1,704,461 | 1.928 |
| 2026-07 | 29,417 | 1,560 | 27,857 | 1,422,351 | 1.609 |
| 2026-08 | 37,603 | 2,738 | 34,865 | 1,783,474 | 2.017 |
| 2026-09 | 34,694 | 3,240 | 31,454 | 1,612,513 | 1.824 |
| 2026-10 | 37,910 | 2,294 | 35,616 | 1,835,210 | 2.076 |
| **total** | **402,462** | **26,687** | **375,775** | **19,304,984** | **21.83** |

At 19.30M rows and 21.83 GB of shard, the above-cap stratum is large enough
to include. It is disjoint from the regular P1 pools by construction (it is
the remainder after the per-band caps) and will be built with the same
header-first, casefold, integrity-gated pipeline if full5 is approved. Build
cost is estimated at 1.5-2 h and 22 GB on `/mnt/c`; it is not built yet.

Replay: propose 25% of total rows, drawn uniformly without replacement from
the six regular P1 pools 2025-12 through 2026-06, seed 235. This includes
2026-03, the full3 month that caused the king-promotion regression. The
9.68M-row replay shard is materialized once by copying existing encoded rows;
no re-encoding and no new source data.

## Rows, steps and time

| component | rows |
|---|---:|
| new top strata 2025-12..2026-06 | 9,726,887 |
| above-cap 2000-2199, all 12 months | 19,304,984 |
| replay, 25% of total | 9,677,290 |
| **total** | **38,709,161** |

Batch 256, one deterministic pass: 151,000 steps cover 38,656,000 rows
(99.863%); 53,161 rows (0.137%) are unseen. At the measured full4 throughput
of 16.279 steps/s this is 9,276 s (2 h 35 m); at the full2 rate of 18.824
steps/s it is 8,022 s (2 h 14 m). Step count is rounded down to the nearest
1,000, as in full2 and full4.

## Learning-rate options

- **A**: constant 3e-4, matching full2, full3 and full4.
- **B**: constant 3e-4 for the first 70% of steps, then linear decay to 3e-5
  over the last 30%. Decay starts at step 105,700 and reaches 3e-5 at step
  151,000.

The optimizer moments and step count are restored from the full4 sidecar in
both options. Option B applies a fresh schedule; no scheduler state is carried
over.

## Pre-registered success rule

Full5 is a success only if both conditions hold:

1. Validation decision cross-entropy improves by at least 0.005 versus full4:
   `CE_full4_validation - CE_full5_validation >= 0.005`, i.e.
   `CE_full5_validation <= 1.420459` against the full4 value 1.425459.
2. In a 600-game arena (300 openings, both colours, reads 400, default
   temperature schedule) full5 versus full4, the bootstrap 95% confidence
   interval lower bound for full5 Elo is greater than 0.

If either condition fails, pretraining stops. No promotion and no pointer
change happen in any outcome. Both the CE result and the Elo estimate with its
interval are reported even when the gate fails.

## Approval

Training starts only on the exact phrase `APPROVE TRAIN full5 A` or
`APPROVE TRAIN full5 B`.
