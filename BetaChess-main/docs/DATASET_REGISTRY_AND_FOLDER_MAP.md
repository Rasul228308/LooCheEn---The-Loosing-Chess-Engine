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
- **"unlabeled Watkins"** → **incorrect**: Watkins artifacts are *labeled ground truth*.
  `tools/watkins_book.py` decodes proof books (`.book`, 44-byte `PN_NODE`) and win-trees
  (`.done/.proof/.rev`, 6-byte `WIN_NODE`) that encode proven W/L/D (and proven winning moves).
  `tools/validate_book.py build` dedups them by FEN into `book_positions.jsonl` with **exact
  W/L/D value labels**; the module notes it is reusable later as weakly-supervised training data.
  It is proof-derived, not unlabeled.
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

## 3. Folder map — one exact canonical mapping (proposal only)

| Current | Canonical home | Disposition |
|---|---|---|
| `tests/` | `tests/` | keep (tests stay tests) |
| `tools/` (CLI commands) | `tools/` | keep (commands stay tools) |
| `docs/`, `protocols/*.md`, `_project_support/docs` | `docs/` | single docs home; move spec/policy `.md` in; keep machine `.json` beside their readers |
| `REPORTS/`, `diagnostics/curated/`, `experiments/` | `research/` (RESEARCH_ROOT, F:) | one finalized-research home |
| `runs/`, `logs/`, `test_results/`, `.agent/` | `runs/` (RUN_ROOT) | one runtime/scratch root |

Not performed yet. **Coordinates required first:** parallel-agent files under
`BetaChess-main/REPORTS/tt_clock_fix/` (untracked) and `BetaChess-main/search/native_search.py`
(modified) must be resolved by their owner before any move. No folder deletion, dataset
recreation, or broad refactor in this pass.

## 4. C: caching assessment (F: vs C:)

Bounded, read-only microbenchmark with the only available representative asset — the iter235
checkpoint (11.1 MB, `F:\backup\workdir-required\BetaChess-main\model_data\`):

| Measure | Result |
|---|---|
| F: read | cold 0.0154 s (715 MB/s), warm 0.0055 s (2028 MB/s) |
| C: read | cold 0.0138 s (802 MB/s), warm 0.0045 s (2453 MB/s) |
| copy F:→C: | 0.0053 s (2082 MB/s) |
| `torch.load` | F: 0.019 s, C: 0.015 s (≈4 ms saved) |
| peak RSS | 539 MB |

- Startup checkpoint loading from F: is already ~20 ms; caching one 11 MB weight saves ~4 ms —
  not meaningful.
- Steady-state batches/sec, GPU waiting, and shard-cache benefit **cannot be measured**: the
  representative `datasets/*` corpora were intentionally removed ("when available"). Blocked.
- Direct F: reads are fast (hundreds to ~2000 MB/s). A small C: cache helps only for *hot small
  files re-read many times in a session* (e.g., the frozen suite / opening sets), not large
  sequential corpora where F: already saturates.
- Caching to C: is **non-destructive to F:** (read-only source) and does not degrade the F:
  drive. Avoid writing many small files *to* the NTFS removable F:.
- Hardware: RTX 2070 (8.59 GB VRAM), 4 CPU cores, 34.29 GB RAM. C: free was ~14 GB vs F: ~109 GB,
  so a large C: cache risks filling C:; keep any cache bounded (≤ a few GB) or on F:.
- No training/eval run was performed; the above is a file/deserialization microbenchmark only.
