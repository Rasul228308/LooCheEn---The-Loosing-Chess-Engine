# Phase IV capped parse optimization (2026-11-22)

Scope: profiling and prototype only. No full-month row build, no download, no
deletion, no production parser replacement. Every command ran under
`timeout 900`. Inputs were the approved 2025-11 and 2026-10 raw dumps.

## 4.1 Profile, first 20,000 game blocks of 2025-11

Unprofiled stage timings, selected games taken from the registered month
selection (5,577 of 20,000):

| Stage | Seconds |
|---|---:|
| zstd stream read + line split | 0.605 |
| header parse | 0.435 |
| block read + header total | 1.315 |
| tokenize all games (`chess.pgn.read_game`) | 51.368 |
| monthly selection (20k timing only) | 0.457 |
| replay selected + row JSONL write | 40.533 |
| baseline total (tokenize all + replay) | 91.901 |
| header-first estimate (header + tokenize selected + replay) | 56.181 |
| estimated speedup | 1.64x |

`cProfile` over the same 20,000 blocks: 236.2 s, 306.3M calls. Top cumulative
costs: `build_rows` 118.6 s; `chess.pgn.read_game` 104.8 s; `board_fen` 67.9 s;
`parse_san` 56.5 s; variant legal movegen 44.7 s; `board.push` 22.0 s. Replay
and FEN generation dominate. `native_core` has movegen/board/search but no PGN
parser or replay path, so there is no native replay candidate today.

Logs: `diagnostics/logs/phase4_profile_20000.log`,
`phase4_profile_cprof.log`, `phase4_profile.prof`.

## 4.2 Header-first prototype

`diagnostics/p4_header_first.py` (scratch, gitignored) reads PGN blocks
line-by-line from zstd, parses only header tags, and routes each game with one
shared header decision to P1 regular, top stratum, or API-gid. Movetext is
tokenized and replayed only for selected games. Stored shard weights are not
touched.

Route check on the first 20,000 blocks of 2025-11, 0.806 s: admitted 15,878;
P1 selected 5,577; top selected 644 versus 642 in the existing top stratum;
API gid 0. The two extras are games with zero mainline plies, so the row
builder writes no rows. No expected top gid was missed.

## 4.3 Exactness gate

| Check | Result |
|---|---|
| P1 2026-10 selection from 419,316 headers | 99,969, matches |
| P1 2026-10 selected-gid hash | `433092b1428908d11622894037e16ba4431091c2c5a8b9c3f10a35b29172d90a`, matches registered |
| P1 2025-11 selection from 334,904 headers | 90,975, matches existing |
| P1 2025-11 selected-gid hash | `12b725dbce6fcb3e31c2bc92ea55a64ac3c3f7a3e65f112270a6aebc9b7eec63`, equals existing |
| 5,000-block 2025-11 subset | 1,541 selected, 1,538 games, 75,511 rows |
| Four gzip outputs, baseline vs header-first | byte-identical SHA-256 in all four splits |
| 5,000-block wall time | 62.139 s -> 37.417 s, 1.661x |
| Full P1 row count 4,964,230 | not rebuilt (cap); existing build report unchanged |

The P1 build counters `99,969 -> 99,887 -> 4,964,230` remain the registered
reference. Only selection and a bounded subset build were reproduced.

## Stop-loss outcome

Parser gain is 1.66x. End-to-end gain including the unchanged 17m55s shard step
is about 1.31x:

| Month | Build now | Header-first estimate | Build + shards now | Build + shards estimate |
|---|---:|---:|---:|---:|
| 2025-11 | 26m28s | 15m56s | 44m23s | 33m51s |
| 2026-10 (scaled) | 33m08s | 19m56s | 51m03s | 37m51s |

Both measures are below 2x. **STOP; keep the current parser.** No production
parser or shard data was changed.

## Next candidates (proposed, not applied)

1. Shard build (17m55s) becomes the largest step after any parse gain. Profile
   it before changing the columnar encoder or worker layout.
2. Replay/FEN is the largest remaining parse cost. A native replay path would
   need a new PGN parser and exactness checks; high risk, not proposed now.
3. One shared header pass across regular, top, and API-gid routing is proven;
   it only helps when those outputs are built from the same month source.
4. Parallel month parsing may trade memory for wall time; measure before use.
