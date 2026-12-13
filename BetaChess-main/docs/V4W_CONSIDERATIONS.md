# V4W considerations (background analysis, read-only)

All numbers below were measured on the machine unless marked UNKNOWN. No recipe,
search flag, config, or model file was changed by these analyses.

## 7.1 King top-1 metric

Script and definition (read, not modified):

- `diagnostics/pilot_eval.py:174-187` marks a row as `king` when the human
  played action has plane 56..58 and the mover's pawn channel is set on the
  action's from-square. Planes 56..58 are pawn king-promotion
  (`encoding.py:98-108`); knight moves on the same planes are excluded by the
  pawn-channel check.
- `beta_chess/metrics.py:policy_row_metrics` ranks all legal actions by the
  model log-probability. `pilot_eval.py:117` computes `king_top1` over
  king rows with `legal_count > 1`, i.e. top-1 is correct when the model's
  legal argmax equals the human move.
- Therefore: rows = validation rows where the human played a king promotion;
  label = the human move; correct = human king-promotion move is the legal
  argmax. This is a human-imitation metric, not an Elo metric.

Validation set: 680,951 rows; 3,553 king rows; all 3,553 have
`legal_count > 1`.

(a) Queen and king promotion both legal: **2,155 / 3,553 = 60.66%**.
Queen-promotion legal count distribution over the 3,553 rows: 0 legal = 1,398;
1 = 2,006; 2 = 143; 3 = 5; 4 = 1.

(b) `king_mass` = model legal-softmax probability on king-promotion actions
divided by probability on all legal promotion actions (K + Q + underpromotions),
averaged over a deterministic 2,000-row sample of the 3,553 king rows.

(c) `king_top1_tie` = top-1 restricted to the 1,210 sampled rows where the
human played king and queen was also legal.

| model | king_top1 sample | king_top1_tie | king_mass | queen_mass |
|---|---|---|---|---|
| V2b | 0.6930 | 0.6264 | 0.54157 | 0.02189 |
| r2 | 0.5800 | 0.4876 | 0.48941 | 0.03259 |
| r3 | 0.5345 | 0.4355 | 0.44546 | 0.04680 |

Full-set reference (existing pilot eval): V2b 0.694061, r3 0.531382;
the 2,000-row sample reproduces both.

Conclusion: the drop is a **real preference change**, not a tie-breaking
artifact. Both the tie-restricted top-1 (0.626 -> 0.488 -> 0.436) and the
tie-free promotion mass (0.542 -> 0.489 -> 0.445) fall monotonically as Elo
rises. The model is shifting probability from king promotions toward other
promotions (queen mass rises 0.022 -> 0.047; the remainder is underpromotions).

## 7.2 Search shortcuts

Read-only review of `native_core/src/search.rs`, `native_core/src/tt.rs`,
`search/native_search.py`, `search/common.py`, `config.py`, `settings.json`.

(a) Behaviour today:

- Exactly 1 legal move: the code has a forced-root fast path at
  `native_core/src/search.rs:1174` that attaches the sole child and clamps the
  budget to ONE simulation (`num_reads = 1`). It is **disabled by default**:
  `config.py:75 forced_root_fast_path: bool = False`; the key is absent from
  `settings.json`. With the current settings a 1-legal-move root still spends
  the full 400 reads. Arena stats confirm this: `forced_root_shortcuts = 0`
  over 300 logged games.
- 2-3 legal moves: no shortcut. Full read budget is spent; no early stop when
  the leading move cannot be overtaken.
- Terminal roots: no NN evaluation, 1 simulation
  (`native_core/src/search.rs:1160-1170`).

(b) Legal-move counts:

Validation (`validation_shards_u8`, 680,951 rows):

| legal moves | rows | % |
|---|---|---|
| 1 | 207,295 | 30.442 |
| 2 | 70,530 | 10.358 |
| 3 | 33,824 | 4.967 |
| <=3 | 311,649 | 45.767 |

Logged arena games (`round_3/arena_best.json`, 300 games, 14,982 plies,
replayed with `chess.variant.AntichessBoard`):

| legal moves | plies | % |
|---|---|---|
| 1 | 5,696 | 38.019 |
| 2 | 1,399 | 9.338 |
| 3 | 635 | 4.238 |
| <=3 | 7,730 | 51.595 |

(c) Transposition table / DAG:

- A Zobrist-keyed transposition table exists (`native_core/src/tt.rs`), is
  depth-preferred, and persists across moves inside a game; it stores q and,
  when available, raw priors plus action indices.
- The search tree is re-rooted after each move; there is no full DAG that
  merges the same position reached by different move orders inside one search.
  TT hits avoid re-evaluation of known positions, but the tree is still a tree.

(d) Proposal (not implemented):

1. Set `mcts.forced_root_fast_path: true`. This is already coded and tested on
   the Rust side. Expected arena saving: 5,696 forced plies x 400 reads =
   2,278,400 of 5,992,800 total reads = **38.0%** on the logged r3 arena set;
   validation exposure would drop by 30.4% of positions. It also removes most
   of the 45.8% <=3-move plies from the search budget.
2. For 2-3 legal moves, stop when the leader's visits exceed the remaining
   reads (or use a reduced budget). Expected additional saving: UNKNOWN until
   instrumented; upper bound from the 2-3-move share is 13.6% of arena plies.
3. Merge transpositions in the tree (same position by different move order).
   The TT already caches evaluations; a tree DAG would additionally share
   visit counts. Expected saving: UNKNOWN without tree instrumentation.

"15,000 reads": **no such setting exists in this repository**. A grep over
`config.py`, `settings.json`, `tools`, `evaluation`, `search`, and `docs` for
`15000|15_000|15,000` with read/node/visit/sim context returned zero matches.
Arena uses 400 reads: `diagnostics/v4w_loop.py:69 READS = 400` and
`evaluation/arena_tournament.py:42 DEFAULT_READS = 400`. Production search is
therefore UNKNOWN; if the 15,000 came from a UI/client setting outside this
repo, the file:line cannot be printed from here.

## 7.3 Oracle metrics

Per-round oracle CE (value CE, log-only). "train" = 20k sample of the round's
oracle train rows; "same" = same-tree holdout; "f3d5" and "book" = fixed
holdouts; book clean n=312.

| model | Elo vs BEST | oracle train | same-tree | f3d5 | book clean |
|---|---|---|---|---|---|
| V2b (BEST r0) | 0 | UNKNOWN | 0.576140 | 0.998708 | 0.999570 |
| r1 (BREAK) | +44.246 | 0.563792 | UNKNOWN | 0.975301 | 0.976035 |
| r2 (IMPROVE) | +41.894 | 0.559241 | 0.555762 | 1.006327 | 1.006739 |
| r3 (IMPROVE) | +60.836 | 0.602953 | 0.569271 | 1.016977 | 1.017917 |

No oracle metric tracks arena Elo across these points: r3 has higher Elo than
r2 but worse (higher) CE on all four oracle sets; V2b has the best f3d5/book
CE while sitting at Elo 0 by definition. With 3 non-degenerate points and
different oracle data per round, any correlation is statistically
meaningless. Say UNKNOWN, not "oracle rows do not help" — the control round
(5.3) is the causal test.

## 7.6 Book FEN replay

Measured by re-running the same deterministic sample as
`diagnostics/v4w_s5_book_certs.py` (25 picks per book, seed `0xC0FFEE+size`,
valid `won`/`lost` nodes with a child, `i % stride == 0`), then replaying the
full parent chain from the antichess start FEN. Corpus: 82 `.book` files,
47,892,748 nodes total.

- sampled 262; FEN replay OK 223; replay fail 39 (14.885%).
- all 39 failures: the node is reached through `parent`, but that parent has
  `child == 0`, i.e. the node is NOT in the parent's child list. Class:
  `orphan_via_parent` 39/39. This is not a legal tree edge.
- subclasses of the 39:
  - `duplicate_move_in_chain` 34 (87.18%): the failing move repeats an earlier
    move in the reconstructed chain. Example `e2e3_a7a5.book` node 34:
    chain moves `e2e3, a7a5, g2g3, e2e3`; the second `e2e3` is illegal on ply 4.
  - `other_illegal_move` 5 (12.82%): chain contains a move that is illegal
    in the replayed position without being a literal duplicate.
- per-file failures (only files with >0): e2e3_a7a5 1; e2e3_c7c6 4;
  g2g3_a7a6 6; g2g3_b7b5 3; g2g3_b8c6 3; g2g3_c7c5 3; g2g3_c7c6 7;
  g2g3_f7f6 2; g2g3_g7g6 2; g2g3_g8h6 8. Other 72 books 0.
- root cause: book `parent` links are not a tree. The child/sibling pointers
  are the authoritative tree; `parent` can point at a node whose `child` is 0
  (detached/transposed bookkeeping), so parent-chain replay invents illegal
  lines.

Repair proposal (NOT implemented, books stay blocked):
1. Traverse from root via `child`/`sibling` only. Do not use `parent` to build
   paths.
2. Replay each move in DFS order from the root FEN. Emit a node only if its
   incoming move is legal in the parent's replayed position.
3. Drop nodes not reachable by child/sibling, or whose incoming move fails
   replay. Log dropped count per file.
4. For true transpositions, key positions by FEN and keep one path; do not
   merge proof numbers across different move orders until the DAG semantics
   are defined.
Expected effect: the 39/262 gap should go to 0 by construction; no book rows
fed to training until a re-run shows 0 replay failures on the fixed sample.

## 7.8 Watkins unique positions per tree and depth

Status: PARTIAL (sampled). Full exact unique count is not feasible inside the
90 min cap: 443,321,479 header nodes across 9 trees, and the win-tree format
stores moves plus child/sibling links, not position keys. Full dedupe needs a
board replay of every node.

Method: deterministic random root-to-leaf walks (`random.Random(235)`), 100,000
sampled nodes per tree; key = FEN + side to move; `skipped=0` for all trees.
Files:
- `docs/v4w_watkins_unique_depth.csv` (per tree)
- `docs/v4w_watkins_unique_depth_by_depth.csv` (per tree x depth bin)

Per tree (header nodes exact, sample 100,000):

| tree | header nodes | unique in sample | fraction | mean depth | max depth |
|---|---:|---:|---:|---:|---:|
| c3e5.rev | 7,789,430 | 27,556 | 0.2756 | 15.962 | 40 |
| e3Nc6.done | 11,095,996 | 11,485 | 0.1149 | 14.536 | 38 |
| e3b5.done | 85,944,996 | 25,503 | 0.2550 | 15.461 | 40 |
| e3c5.done | 228,501,054 | 30,030 | 0.3003 | 15.465 | 42 |
| e3c6.done | 2,168,148 | 17,515 | 0.1752 | 15.031 | 40 |
| e3e6.done | 46,946,886 | 4,254 | 0.0425 | 14.457 | 38 |
| e3g5.done | 46,907,821 | 14,100 | 0.1410 | 15.440 | 42 |
| easy12.done | 1,402,816 | 15,601 | 0.1560 | 16.017 | 40 |
| f3d5_new.proof | 12,564,332 | 14,757 | 0.1476 | 15.759 | 40 |

Aggregate sample by depth bin (all 9 trees, 900,000 sampled nodes):

| depth | sampled | unique | fraction |
|---|---:|---:|---:|
| 0-4 | 153,988 | 1,426 | 0.0093 |
| 5-9 | 148,600 | 14,564 | 0.0980 |
| 10-14 | 137,491 | 25,029 | 0.1820 |
| 15-19 | 130,221 | 29,455 | 0.2262 |
| 20-24 | 127,876 | 30,410 | 0.2378 |
| 25-29 | 124,730 | 30,579 | 0.2452 |
| 30-34 | 73,510 | 25,916 | 0.3526 |
| 35-39 | 3,556 | 3,394 | 0.9544 |
| 40-49 | 28 | 28 | 1.0000 |
| >=50 | 0 | 0 | UNKNOWN |

Interpretation: duplicate positions are common near the root and fall sharply
with depth; beyond depth 35 almost every sampled node is unique. The earlier
30,000-row sample (`diagnostics/logs/v4w_s5_watkins_summary.json`) reported
unique fraction 0.4765; that sample mixed tree sizes and is not directly
comparable. Exact per-tree whole-tree counts and exact depth histograms remain
UNKNOWN. Next run can resume by increasing `WANT` and using the same seed.


@193@

## 7.4 Memory report

Measured 2026-12-13T23:21Z, round 4 phase `train` (GPU RTX 2070, 8 GB).
Sources: `/proc/<pid>/smaps_rollup`, `/proc/<pid>/status`, `pmap -x`, and
`health.jsonl`. All values are measured; arena workers are UNKNOWN here because
this snapshot is before the round-4 arena phase.

| role | PID | RSS MB | PSS MB | PSS anon MB | PSS file MB | private dirty MB | shared clean MB | RssFile MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| loop driver | 78312 | 423.0 | 315.1 | 281.0 | 34.2 | 281.0 | 142.0 | 147.6 |
| trainer (`full_run5 --worker`) | 86707 | 1964.0 | 1774.6 | 1416.4 | 282.2 | 1492.5 | 263.4 | 471.5 |
| DataLoader worker 0 | 86917 | 1685.0 | 1416.7 | 1282.8 | 133.9 | 1282.1 | 400.5 | 390.0 |
| DataLoader worker 1 | 86933 | 1690.0 | 1421.7 | 1288.1 | 133.6 | 1287.1 | 400.4 | 389.9 |

Totals: RSS 5,762 MB; PSS 4,928 MB; RSS minus PSS = 834 MB (shared pages
counted once in PSS, twice or more in RSS). This is accounting, not a leaked
copy: no process holds a second in-RAM copy of the 17M-row pool.

Details:
- `VmRSS`/`VmHWM` trainer 1,964/1,964 MB; workers 1,685/1,698 MB. `VmLck=0`,
  `VmPin=0` for all three: pinned host memory is not visible as locked pages.
  Pinned prefetch buffers are small by construction: 2 workers x prefetch 4 x
  batch 256 x 1,024 state bytes = 2.1 MB, plus policy tensors (< 10 MB total).
- `pmap -x`: trainer address space 54,008,952 kB, RSS 2,010,960 kB, dirty
  1,528,188 kB; worker address space about 71,755,660 kB, RSS 1,617,672 kB,
  dirty 1,245,828 kB. The large address space is CUDA/runtime mappings, not RAM.
- Memmapped file pages in RSS: `RssFile` 471.5 MB trainer, 390 MB per worker;
  PSS file only 282/134 MB because the two workers share clean file pages.
  The human pool is opened with `mmap_mode="r"` (`beta_chess/human_shards.py:271`,
  `open_pool(..., memmap_arrays=True)`), so the corpus is not loaded into RAM.
- Frozen KL model: checkpoint 10.5 MB, loaded once in the trainer as a second
  `ChessNet` on GPU (`beta_chess/trainer.py:344-352`); workers do not load it.
  Resident/PSS contribution is below the 1 MB rounding of this table; exact
  CPU/GPU bytes UNKNOWN.
- DataLoader workers: 2 (`num_workers=2`, `full_run5_driver.py:211`), one per
  worker process above. Each builds `BoardData` for all six human shard dirs
  plus the oracle shard on first access.
- Arrays that exist twice: `q_values` and `values` both map the same
  `values.npy` (`human_shards.py:328` called twice); `sources` is a Python
  string list and `source_codes` an int8 copy of the same labels
  (`data_loader.py:1729-1730`). Both are real duplicate representations, but
  file pages are shared, so PSS does not charge the mapped file twice.
- Per-worker array sizes at 17,145,534 replay rows (float32 unless noted):
  `values` 68.6 MB, `q_values` second mapping 68.6 MB, `game_weights` 68.6 MB,
  `moves_left` 68.6 MB (all NaN), `policy_weights` 68.6 MB,
  `value_weights` 68.6 MB, `source_codes` 17.1 MB, `sources` list about
  137 MB of pointers plus shared label strings.

Concrete reductions (not implemented; no code changed):
1. Drop the `sources` Python list and use `source_codes` in the sampler:
   about 137 MB per DataLoader worker, 274 MB for two workers, plus the
   transient `tolist()` spike at startup.
2. Do not allocate `moves_left` as a full NaN array when no row uses it:
   a zero-stride scalar or lazy accessor saves 68.6 MB per worker, 137 MB total.
3. Map `values.npy` once and use it for both `values` and `q_values`: up to
   68.6 MB RSS per worker, 137 MB total; PSS saving is smaller because the
   pages are shared.
4. Avoid the `np.ascontiguousarray(cd.sources).astype(np.int8)` copy when the
   source array is already int8: 17.1 MB per worker, 34 MB total.

Peak measured during the data build (23:20Z): data worker RSS 2,231 MB,
PSS 2,156 MB; it dropped to 0 when the build exited. MemAvailable stayed above
21.8 GB; swap 39.6 MB; disk free 91.15 GB.

## 7.7 LCTB brute-force test

Command (single worker, nice/ionice):
`nice -n 19 ionice -c3 python diagnostics/v4_s2_tb_crosscheck.py --limit 5000 --seed 235 --depth 12 --node-cap 10000 --workers 1 --out /tmp/opencode/lctb5000.csv --summary /tmp/opencode/lctb5000_summary.txt`

Result (fresh 5,000-position run, 895.1 s):
`FINAL {'agree': 1059, 'contradiction': 0, 'unresolved': 3941, 'decoder_none': 0}`
- 3-piece: agree 471, contradiction 0, unresolved 2,029.
- 4-piece: agree 588, contradiction 0, unresolved 1,912.
- Unresolved share: 3,941/5,000 = 78.82%. No decoder miss (`decoder_none=0`).

Interpretation: on every position the brute force could resolve inside depth 12 /
node cap 10,000, it agrees with LCTB. There are zero contradictions, so this test
does not show a data or convention bug. The 78.82% unresolved are not
contradictions; they are positions where the bounded brute force returned
`None`. Raising depth/node cap would reduce them but is not needed to test
parity because unresolved is not a mismatch.

KPK side-to-move convention test:
- FEN `8/8/8/8/8/4kp2/8/5K2 b - - 0 1`; pieces `pieces bPf3 bKe3 wKf1 O`
  (black to move marker) -> LCTB `Result is 1 Win index 72890`.
- Same board, white to move; pieces `pieces bPf3 bKe3 wKf1` ->
  LCTB `Result is 1 Win index 7066`.
- Python brute force depth 30: black-to-move Win (15 nodes); white-to-move Win
  (3 nodes).
Both conventions agree Win. The earlier claim that external LCTBv1 returns
Draw on this KPK position is NOT reproduced; the source of that claim is
UNKNOWN. No convention flip is needed on this test.

Decision: keep books/endgames BLOCKED for training. This test passes the
no-contradiction criterion but does not provide 0 unresolved; do not feed
endgames or books to training until a parity run with 0 mismatches (and an
agreed unresolved policy) exists. LCTB correction code is unchanged.
