# Full run 5 (full5-lite) — approved plan

Date: 2026-11-25. Status: approved by the user phrase `APPROVE TRAIN full5-lite
B`; execution follows this document and results go to
`docs/FULL_RUN5_REPORT.md`. No promotion and no pointer change in any outcome.

Base: `model_data/full4_iter1.pth.tar` (sha256
`f0f958a1bcd0115ffb352750fd7b6f260c096905e993c06edd1e9e9aea502721`,
11,051,475 bytes) plus its optimizer sidecar
`model_data/full4_iter1.pth.tar.resume.pt` (sha256 prefix `e375d904`,
`optimizer_steps` 52,000). Both are hash-verified before the run starts.

## Data

New top strata, built 2026-11-25 with header-first parsing, casefold account
matching, the 50-account top set, `--drop-frozen-eval`, and the regular P1
selection as the disjointness source. All seven pools passed the integrity
gate with zero game-id overlap against every regular and top pool.

| month | games | rows |
|---|---:|---:|
| 2025-12 | 28,305 | 1,411,804 |
| 2026-01 | 29,201 | 1,447,890 |
| 2026-02 | 23,900 | 1,189,718 |
| 2026-03 | 26,559 | 1,330,531 |
| 2026-04 | 25,105 | 1,261,194 |
| 2026-05 | 29,969 | 1,515,224 |
| 2026-06 | 30,619 | 1,570,526 |
| **total** | **193,658** | **9,726,887** |

The above-cap stratum (2000-2199, 19,304,984 rows counted in the earlier
proposal) is **not built and not used** in this run. The 2200+ band has zero
above-cap games in every month.

Replay: 3,242,296 rows = `ceil(9,726,887 / 3)`, i.e. 25% of the 12,969,183-row
total, drawn uniformly without replacement from the concatenation of the seven
regular P1 pools 2025-12..2026-06, seed 235. The index is a runtime view
(`full5_replay_index.npy`); no replay shard is materialized and no row is
re-encoded.

Pool: 9,726,887 top rows + 3,242,296 replay rows = **12,969,183 rows**.

## Chunks, segments and steps

- 512-row chunks; 25,330 full chunks exist (the 383-row tail is excluded).
- One seed-235 permutation of all 25,330 chunk ids; the first 25,000 chunks are
  used (12,800,000 rows); 330 chunks (168,960 rows) stay unused.
- The 25,000 chunks are cut sequentially into 10 segments of 2,500 chunks.
  Segment k is 5,000 batches of 256 rows = 5,000 optimizer steps; 50,000 global
  steps in total. Rows are shuffled inside a chunk and chunks inside a segment
  only (segment k shuffle seed 235+k); no shuffle crosses a segment boundary.
- Batch 256, AMP, grad clip 1.0, `legal_mass_lambda` 1.0, top-mover multiplier
  1.0, `passes=1`, no internal validation loop.

## Learning-rate option B

Constant 3e-4 from global step 1 through step 35,000, then linear decay to 3e-5
(factor 0.1) at step 50,000, applied after each optimizer step and computed from
the global step (`global_step_offset + local step`). Optimizer moments and step
count come from the full4 sidecar; no scheduler state is carried over.

## Execution, checkpoints and probes

Each segment is a separate trainer invocation that loads the previous boundary
model plus sidecar and writes an atomic boundary: model checkpoint, resume
sidecar, then a manifest with both sha256 values, global step, segment index,
seeds and probes. All 10 boundary models are kept; the last two sidecars and
manifests are enough to resume, and every resume verifies hashes first.

A `PAUSE` file in the run directory is checked at every segment boundary; when
present the supervisor exits 0 with status `PAUSED`. A killed worker resumes at
the last verified boundary; the supervisor auto-resumes up to 2 times, then
fails closed.

Per-segment probes are log-only: the fixed 20,000-row validation probe CE, the
3,553 validation king rows (top-1 and mean p), steps/s and major faults/s. The
step-0 probe baseline is the full4 model's 20,000-row CE, 1.438111.

Abort rules, unchanged: non-finite loss; probe CE above the step-0 baseline on
two consecutive boundaries after step 5,000; throughput below 8 steps/s over
global steps 6,000-10,000.

## Pre-registered success rule

Full5-lite is a success if **either** condition holds:

1. Validation decision cross-entropy `CE_full5_validation <= 1.420459` (the
   0.005 improvement over the full4 value 1.425459), **or**
2. In the full5-versus-full4 arena the bootstrap 95% confidence-interval lower
   bound for full5 Elo is greater than 0 over 600 games.

Guardrail: `CE_full5_validation <= 1.4285` (no more than +0.003 regression).
If neither success condition holds, pretraining stops.

Arena protocol: the default 150-opening validation suite run twice with opening
seeds 235 and 236, both colours, reads 400, default temperature schedule, 600
games in total; plus 300 games versus iter236 and the no-king-available table.
The CE result, both 300-game results, the pooled 600-game estimate with its
interval, and the gate outcome are reported even when the gate fails.

## Approval

Approved phrase: `APPROVE TRAIN full5-lite B` (user, 2026-11-25). The earlier
phrases `APPROVE TRAIN full5 A` / `B` referred to the larger proposal and are
superseded by this document.
