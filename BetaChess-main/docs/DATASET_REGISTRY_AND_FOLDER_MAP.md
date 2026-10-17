# Dataset registry, corrected inventory, and folder map (proposal)

Status: proposal / record. No moves, deletions, dataset recreation, or bulk transfers have
been performed. The position-set inventory delivered earlier is superseded by the corrected
section below.

## 1. Logical dataset registry (roles, not files)

`datasets/` is gitignored and currently **absent on both C: and F:** — removed intentionally by
the owner. These entries record the *logical role* and the *future configured location*; they
are not an incident report and nothing is to be restored or regenerated without approval.

Source identity is the `source` tag in `beta_chess/data_loader.py:SOURCE_CODES`
(`selfplay=0, lichess=1, book=2, solved=3, legacy=4, opening_book=5, human=6, unknown=7,
lichess_bot=8`). `human_antichess_strict` rows are human-only and all tagged `lichess`;
`human`/`lichess_bot` are reserved forward-compat slots.

| Family | Source tag(s) | Label semantics | Future configured location (config field) | Train/eval |
|---|---|---|---|---|
| External human games | `lichess` (reserved `human`, `lichess_bot`) | played move policy + game outcome W/L/D → value | `datasets/human_antichess_strict` (`data.human_data_dir`) under ASSET_ROOT | train |
| Book-derived training | `book`, `opening_book` | book move policy (weakly supervised); proof/opening outcomes | `datasets/book` (`data.book_data_dir`), `datasets/opening_book` (`data.opening_book_data_dir`) | train |
| Book start positions | — (roots) | start-position distribution for self-play roots | `datasets/book_starts` (`book_starts.data_dir`) | train (rollout roots) |
| Self-play generations | `selfplay` | MCTS visit distribution → policy; game outcome → value; provenance in `_replay_provenance_sources.jsonl` | `datasets/iter{N}/` (`pipeline.py`, replay walker), `datasets/legacy_selfplay` (`legacy_generation.output_dir`) | train (replay pool) |
| Legacy model data | `legacy` | historical model outputs | `datasets/legacy_model` (`data.legacy_data_dir`) | train |
| Opening starts (frozen sets) | — | position identity (FEN) | `evaluation/openings/*.fen`, `search_quality_suite.json`, `protocols/phase26_fen_schedule.json` | eval |
| Frozen evaluations | — | fixed held-out positions / proof corpus | `datasets/solved` (`data.solved_data_dir`), `datasets/solved_val` (`data.solved_val_dir`), `datasets/holdout` (`metrics.holdout_dir`), `datasets/watkins` (`book_validation.book_dir`), `datasets/shadow_sprt_validation.jsonl` | eval (must not enter training) |

Train/eval boundary is strict: `solved`, `solved_val`, `holdout`, and `watkins/book_positions`
are evaluation-only. Shared readers/schema are desirable (one loader contract) but source
identity, label semantics, generation provenance, and the train/eval boundary stay separate.

## 2. Corrected position-set inventory

Three descriptions from the earlier chat inventory are corrected:

- **"embedded"** → these are *source-embedded literal fixtures*, not corpora: `START_FEN` in ≥7
  files; `tools/audit_evaluator.py:48` OPENINGS (13 first-move seeds, tagged win/draw/loss);
  `tools/benchmark_search_fast_path.py:52` POSITIONS (3); `tests/test_tt_clock_reuse.py:30-34`
  (4 FENs = 1 board × 4 halfmove clocks 0/60/98/100).
- **"unlabeled Watkins"** → **incorrect as a blanket claim**: the corpus is not uniformly labeled,
  and exact W/L/D is available **only where the source/decoder establishes it**. `tools/watkins_book.py`
  decodes `.book` (44-byte `PN_NODE`) and win-trees (`.done/.proof/.rev`, 6-byte `WIN_NODE`);
  `tools/validate_book.py` (`_book_class`, `extract_wintree`, dedup/reconcile) distinguishes:
  - **proved win** — `.book` node `bad==0` (and not `good==0`); win-tree node whose side to move is
    the proven winner (`determine_winner`); `winning_moves` are the proved winning moves.
  - **proved loss** — `.book` node `good==0` (and not `bad==0`); win-tree loser nodes, whose
    explored replies are labelled `loss`.
  - **proved draw** — `.book` node with `good==0 and bad==0`.
  - **non-win/non-loss bounds** — `.book` node with both `good>0 and bad>0`: no zero-bound proof,
    classified `unproven`; this is a bound/search state, not an exact outcome.
  - **unresolved / excluded** — win-trees where `determine_winner` returns `None` (bounded DFS
    `budget=40000`, `depth>300`) are excluded from the hard set; `.book` `unproven` nodes likewise
    carry no exact label.
  - **contradictory** — cross-source dedup where two non-`unproven` classes disagree is flagged
    `contradictory` and excluded from accuracy.
  - **heuristic labels** — win-tree loser-node child moves are labelled `loss` from *explored*
    replies (not an exhaustive proof); `detect_format` is heuristic; `value_accuracy` uses a ±0.1
    draw tolerance and sign match, not exact equality.
  `book_positions.jsonl` is therefore a mix of proved and unproved/derived labels; it is reusable
  as weakly-supervised data only where the label class is exact.
- **"duplicate schedule"** → **incorrect**: `protocols/phase26_fen_schedule.json` is not a copy of
  the arena pool. It is a derived *manifest* (`fen_file_sha256=e147350f...`, `num_fens=60`,
  `seed=20260926`, `ordered_fen_schedule_sha256=4665424962a01c889da7186d343508cda76c854866683f95f522bfd8f1994daf`,
  `total_pairs=2000`) that references the same FEN source **by hash** and stores no positions.

Identity distinction (three levels, do not conflate):
- **board identity** — piece placement only.
- **clock-sensitive input identity** — FEN fields 1–4 (board, side-to-move, castling,
  en-passant) plus halfmove clock (field 5): clock-aware consumers (TT/`tt_clock_reuse`) treat
  the same board+stm with different halfmove clock as *distinct inputs*.
- **repetition history** — draw-by-repetition depends on move history not captured by any FEN,
  so identical FENs can be distinct game states.

Canonical position identity key = FEN fields 1–4; add halfmove clock for clock-sensitive
consumers; add repetition/history for repetition-aware consumers. Board-only must never collapse
clock-sensitive or repetition-sensitive states.

## 3. Folder map — five canonical homes (proposal only)

| Current | Canonical home | Disposition |
|---|---|---|
| `tests/` | `tests/` | **automated tests** stay in `tests/` |
| `tools/` (CLI commands) | `tools/` | **runnable commands** stay in `tools/` |
| `docs/`, `protocols/*.md`, `_project_support/docs` | `docs/` | **one documentation home**; move spec/policy `.md` in; keep machine `.json` beside their readers |
| `REPORTS/`, `diagnostics/curated/`, `experiments/` | `research/` (RESEARCH_ROOT) | **one finalized-research home** |
| `runs/`, `logs/`, `test_results/`, `.agent/` | `runs/` (RUN_ROOT) | **one ignored temporary-run/output root** |

Not performed yet. **Coordinates required first:** parallel-agent files under
`BetaChess-main/REPORTS/tt_clock_fix/` (untracked) and `BetaChess-main/search/native_search.py`
(modified) must be resolved by their owner before any move. First execution patch (section 6):
`test_results/` → `runs/test_results/`. No folder deletion, dataset recreation, or broad refactor
in this pass.

## 4. Small-file observed load performance (not training throughput)

This is a single-file **observed** measurement on one asset. It is **not** a benchmark of the F:
USB device's sustained training throughput, nor of shard/batch throughput or GPU idle time.

- Asset: `F:\backup\workdir-required\BetaChess-main\model_data\current_net_b8c128_iter235.pth.tar`,
  exactly **11,054,055 bytes (10.54 MiB)**, mtime 2026-09-04.
- Procedure (one process): 2 read passes per location (1 MiB `read()` loop, no hashing), then one
  `shutil.copy2` F:→C:, then one `torch.load(..., map_location="cpu", weights_only=False)` per
  location.
- Timing boundaries: `time.perf_counter()` around exactly (a) the open+read loop, (b) `copy2`, and
  (c) `torch.load`. Setup, imports, and model construction are outside the timed regions.
- Repetitions: 2 reads each (F: and C:), 1 copy, 1 `torch.load` each. Single run; no median or
  confidence interval.
- Observed results (MB/s uses 11.054 MB / elapsed):

| Operation | Pass 1 | Pass 2 |
|---|---|---|
| F: read | 15.4 ms (715 MB/s) | 5.5 ms (2028 MB/s) |
| C: read (fresh copy) | 13.8 ms (802 MB/s) | 4.5 ms (2453 MB/s) |
| copy F:→C: | 5.3 ms (2082 MB/s) | — |
| `torch.load` | F: 19 ms | C: 15 ms |

- Cache treatment: **no cache was dropped and cache state was not verified.** The F: file had been
  read earlier for backup/hash work, so pass 1 cannot be called "cold"; pass 2 is warmer. The C:
  copy was freshly written, so its pass 1 may be partly served from the OS write-back cache. All
  numbers are *observed*, not cold-cache.
- Copy flush/verification: `shutil.copy2` copies data and metadata but was **not** followed by
  `fsync`/flush or a hash comparison; copy durability and byte-identity were not verified.
- Memory: 539 MB is **end-of-process RSS** (`psutil.Process().memory_info().rss`), not a sampled
  peak.
- Interpretation limited to this file: an ~11 MB checkpoint deserializes from F: in ~19 ms; a C:
  copy saved ~4 ms. This says nothing about sustained F: USB read/write under training, nor about
  batches/sec or GPU waiting.
- Shard/batch and GPU-wait measurements remain **blocked**: the representative `datasets/*`
  corpora were intentionally removed ("when available").
- Hardware context: RTX 2070 (8.59 GB VRAM), 4 CPU cores, 34.29 GB RAM; C: free ~14 GB, F: free
  ~109 GB at measurement time.
- Caching viability (qualitative, not a throughput proof): caching to C: is non-destructive to F:
  (read-only source). Because C: free was ~14 GB, any cache must be bounded or placed on F:.

## 5. Source-schema test failures — classification

Two of the eight full-suite failures are `AssertionError: np.int8(0) != 'selfplay'`:
`tests/test_columnar.py:380` (`test_from_columns_tensor_contract`) and
`tests/test_core.py:250` (`test_old_selfplay_rows_remain_dataset_compatible`).

Classification: **obsolete assertions, not unresolved behavior.**

- Both assert `sample[8] == "selfplay"` (a string).
- The current, intentional contract returns the canonical int8 source code at tuple index 8:
  `BoardData.__getitem__` returns `self.source_codes[idx]` (`beta_chess/data_loader.py:1581`,
  "int8 source code — no string round-trip on hot path"). String labels remain available via
  `ds.sources` (`data_loader.py:1546`) and `ds.source_counts()`, and the sampler keys off
  `self.sources`. `collate_sparse_batch` and provenance consumers also use the code form.
- The int8 contract landed in commit `0e8d0d1`; these two tests were not updated then.
- The owning-agent report independently classifies the same failures as pre-existing, reproduced
  on baseline `b4ef8a6` (`REPORTS/tt_clock_fix/REPORT.md:92-99`).
- Proposed correction (not applied; owner agreement required): change the assertion to
  `int(sample[8]) == SOURCE_CODES["selfplay"]` (or `ds.source_codes[0] == SOURCE_CODES["selfplay"]`).
  No engine change is implied.

## 6. Bounded consolidation proposal — first exact patch (for review)

Canonical homes: `docs/` (documentation), `research/` (finalized research, RESEARCH_ROOT),
`runs/` (ignored runtime/output, RUN_ROOT), `tests/` (automated tests), `tools/` (runnable
commands). **Not executed.**

Selected group: the thin generated test-report directory `test_results/` — 21 files, 35,385 bytes
total, gitignored. It is non-overlapping with engine modules, datasets, backups, selected weights,
and parallel-agent work (`REPORTS/tt_clock_fix/` is excluded).

Exact mapping:
- Source `BetaChess-main/test_results/` → destination `BetaChess-main/runs/test_results/`
  (canonical runtime root; already gitignored).
- All 21 files move.

Unique content to preserve:
- `test_results.json` (14,407 B; master summary)
- `mini_arena.json` (5,004 B)
- `policy_analysis.json` (2,096 B)
- `search_benefit.json` (1,810 B)
- `value_calibration.json` (892 B)
- `cross_iteration_divergence.json` (893 B)
- `checkpoint_integrity_master.json` (863 B)
- `arena_game_0..3.pgn` (409 / 627 / 409 / 627 B)

Obsolete/regenerable to remove (not move):
- `checkpoint_integrity_iter0..3.json` (187 B each) — **verified fully contained** in
  `checkpoint_integrity_master.json`; remove.
- `forward_pass_sanity_iter0..3.json` (698–706 B) — per-iteration sanity scratch, regenerable, no
  aggregate present; removal candidate (owner decision).
- `existing_tests_output.txt` (3,709 B) — raw output; the compact result is
  `existing_tests_summary.json`; remove the raw log.
- Keep `existing_tests_summary.json` (88 B; compact metric: 23 total / 22 passed / 1 failed) until
  the existing-suite failure is resolved or the run is superseded.

References to update (exact):
- `tests/test_models.py:20` `RESULT_DIR = .../test_results` → `.../runs/test_results`
  (line 766 writes `test_results.json` there).
- `docs/EXPERIMENT_INDEX.md:38`, `docs/REPOSITORY_MAP.md:34`,
  `docs/repository_cleanup_decisions.md:30`, `docs/repository_retention_policy.md:39`,
  `protocols/repository_concision_and_replay_horizon_report.md:18`, `pyproject.toml:100`
  (`"test_results"` exclusion), and the folder-map row above.

Notes:
- `experiments/` is empty (0 files) and already gitignored; it can be removed in the same patch as
  a no-content cleanup (no move).
- `REPORTS/` is excluded from this patch: it contains the parallel agent's `tt_clock_fix/` work.
- `diagnostics/` (918 files, 129.6 MB) is a later, separately scoped research-home move.
- `_project_support/` (local-only docs) needs a docs-home decision and is excluded here.
- No dataset cache, corpus generation, training, history rewrite, push, or bulk migration.
