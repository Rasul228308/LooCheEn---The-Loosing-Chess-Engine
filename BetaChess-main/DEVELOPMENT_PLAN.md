# BetaChess Development Plan

This document tracks current status, known issues, and prioritized next steps. For design rationale and deep dives, see [ARCHITECTURE.md](ARCHITECTURE.md). For contributor tooling and setup, see [CONTRIBUTING.md](CONTRIBUTING.md).

---

## Guiding Principles

1. **Antichess rule correctness first.** Every feature must handle mandatory-capture semantics correctly.
2. **Measure before optimizing.** No rewrite or architecture change without profiling evidence.
3. **One variable at a time.** Each change is a hypothesis — isolate it.
4. **Python for experimentation, lower-level only for measured hot paths.**
5. **LC0 is an engineering reference, not code to port.** Antichess rules and GPL-3.0 constraints prohibit direct adaptation.

---

## Implementation Phases

### Phase 1: Correctness & Reproducibility ✅ Complete

- Pinned/bounded dependency versions
- Move encode/decode roundtrip tests
- Terminal-value tests for Antichess wins/losses/draws
- Separate MCTS modes: `selfplay`, `eval`, `analysis`
- Root noise disabled outside self-play
- Checkpoint best/final overwrite fix
- Deduplication of current-iteration training data
- Clarified `num_iterations` semantics
- Arena checkpoint discovery fix

### Phase 2: Measurement ✅ Complete

- Benchmark script (inference positions/sec, MCTS reads/sec)
- Training source mix and sample count logging
- Policy loss and value loss tracked separately
- Validation source count logging

### Phase 3: Data Mixing ✅ Complete

- Weighted dataset rows (per-source weights)
- Source-aware loss weighting
- Dataset-level source quotas
- Backward compatibility for old datasets
- Preprocessed shard loading

### Phase 4: Lichess Import ✅ Complete

- Stream `.pgn`, `.pgn.gz`, `.pgn.zst` files
- Filter by variant, rating, time control, termination
- Convert to NPZ shards with source/weight metadata
- Importer and shard loading tests

### Phase 5: Opening & Solved Data ✅ Complete

- Book-start support for self-play with decay
- Book/solved data loaders
- Configurable max book plies and source weights
- Evaluation disables forced book moves
- 3-piece endgame tablebase generation (K+PvK, K+QvK, K+RvK, K+NvK, K+BvK)

### Phase 6: Evaluation Gate ✅ Complete

- Deterministic model-vs-model evaluation
- Promotion decisions saved to `promotion_history.jsonl`
- Configurable promotion threshold
- Endgame validation co-filter (hard reject at −5%, soft raise at −0%)

### Phase 7: Performance Profiling ✅ Foundation Complete

**Done:**
- Profiling infrastructure before optimization
- Batched MCTS leaf deduplication
- Terminal value caching on immutable nodes
- Caching plan defined (3 tiers — see [ARCHITECTURE.md](ARCHITECTURE.md))

**Pending (see Priority B below):**
- Stockfish game generation bottleneck fixes (7 concrete fixes, ~20-35% gain)
- MCTS `deepcopy(board)` overhead reduction
- Cross-move TT persistence
- Encoding cache

---

## Known Bugs & Limitations

### Fixed (post-audit)

| # | Bug | Fix | Date |
|---|-----|-----|------|
| C1 | 4 `load_settings()` clones reading settings.json independently | Bridged to single `config.load_config()` | 2026-07 |
| C2 | `beta_chess.py` monolithic 2376-line file | Split into 7 sub-modules (model, loss, data_loader, curriculum, checkpoint, diagnostics, trainer) | 2026-07 |
| C3 | No `__init__.py` — not importable as package | `beta_chess/__init__.py` + sub-module `__init__.py` files | 2026-07 |
| C4 | `white_result_value()` duplicated in 3 files | Centralized in `utils.py` (remaining 3 files pending final switch) | 2026-07 |
| C5 | No typed configuration | `config.py` with 10 dataclasses, `_filter_for_dataclass()` for comment-key safety | 2026-07 |
| C6 | `generate_legacy_games.py` monkey-patching 6 architecture globals via `setattr` | `ChessNet` accepts architecture params directly | 2026-07 |
| C7 | No CI/CD | GitHub Actions CI (lint + unittest on 3 Python versions), pre-commit hooks (ruff, whitespace, JSON/YAML/TOML) | 2026-07 |
| C8 | Settings JSON breaking on `_comment_*` keys | `_filter_for_dataclass()` strips unknown keys before constructor | 2026-07 |
| C9 | TensorBoard import crashes without tensorboard pkg | Lazy `SummaryWriter` import + `writer is not None` guards | 2026-07 |

### Open

| # | Bug | Priority | Notes |
|---|-----|----------|-------|
| O1 | Frequent `copy.deepcopy(board)` in MCTS | High | Major bottleneck — requires profiling to confirm |
| O2 | Requirements unpinned | Low | `pyproject.toml` has bounds, but no lock file |
| O3 | `white_result_value()` still in 3 files (`MCTS.py`, `human_import.py`, `generate_stockfish_data.py`) | Low | `utils.py` version exists, switch remaining callers (D2.5) |
| O4 | `load_settings()` still exists as transitional bridge in `_legacy.py`, `MCTS.py`, `pipeline.py` | Low | Delete in D2.4 once globals are removed |
| O5 | 55 config globals still exist in `_legacy.py` as transitional shims | Low | Delete in D2.3 after train() converted |
| O6 | `test_models.py` checkpoint tests fail (arch mismatch — 8-block checkpoints vs 12-block default) | Low | Re-save checkpoints with current architecture, or add 8-block test path |
| O7 | `os.chdir()` still needed in `test_models.py` for `settings.json` path resolution | Low | Fix in A7 via `conftest.py` fixture |

---

## Priority A: Codebase Restructuring (Highest Priority) 🔄 In Progress

The current monolithic structure is the single biggest friction point. Three files (`beta_chess.py` ~2100 lines, `pipeline.py` ~1129 lines, `MCTS.py` ~962 lines) each mix 5-8 responsibilities. This imposes a "development velocity tax" on every edit.

### Target Package Structure

```
BetaChess-main/
├── beta_chess/          # model.py, loss.py, data_loader.py, curriculum.py,
│                        # trainer.py, checkpoint.py, diagnostics.py, config.py
├── search/              # mcts.py, self_play.py, transposition.py
├── data_generation/     # stockfish.py, lichess_import.py, solved_endgames.py,
│                        # opening_book.py, variantsbot.py, book_starts.py, legacy.py
├── evaluation/          # arena.py, promotion.py, benchmark.py
├── tools/               # audit.py, onnx_export.py, advisory_hook.py
├── encoding.py          # standalone
├── utils.py             # shared: white_result_value(), path helpers
└── pipeline.py          # slim: CLI + dispatch only
```

### Implementation Steps (Incremental — do NOT big-bang)

1. ✅ **Create `utils.py`** — centralize `white_result_value()` (deleted from 3 source files), hardcoded paths (`SETTINGS_PATH`, `MODEL_DATA_DIR`, `DATASETS_DIR`, `ENGINE_PATH`), `get_project_root()` helper
2. ✅ **Create `beta_chess/config.py`** — single `load_config()` returning a typed config object, called exactly once by `pipeline.py`, all modules receive config via parameter injection. Delete 5 duplicate `load_settings()` calls
3. ✅ **Split `beta_chess.py`** — extract `model.py` (pure architecture), `loss.py`, `data_loader.py`, `curriculum.py`, `trainer.py`, `checkpoint.py`, `diagnostics.py`. Re-export all from `__init__.py`
4. 🔲 **Split `MCTS.py`** — extract `search/mcts.py` (pure UCT, takes inference callable) and `search/self_play.py` (game loop + NPZ saving)
5. 🔲 **Slim `pipeline.py`** — CLI args → load config → dispatch subprocesses → wait. All orchestration becomes function calls
6. 🔲 **Create packages** — `data_generation/`, `evaluation/`, `tools/` with `__init__.py`
7. 🔲 **Fix imports** — add `__init__.py` everywhere, fix test imports (remove `sys.path` hacks)

### Migration Strategy

Each step: create new module → copy relevant code → update imports in ALL consumers → run tests → delete from old location. Keep re-exports during transition so old code works while moving piece by piece. Dependency direction: `config` ← `model` ← `loss` ← `data_loader` ← `trainer`. `pipeline` imports everything downstream.

### Risk Assessment

| Risk | Severity | Mitigation |
|------|----------|------------|
| Import breakage | Medium | Keep re-exports; run tests after every file move |
| Circular imports | High | Strict dependency direction enforced |
| Silent config change | Medium | Config integrity test (old vs new equality for every key) |
| Test breakage | Low | Tests are the canary — fix as you go |

---

### A4: Split MCTS.py → search/ Package

**Goal:** Extract MCTS algorithm from orchestration. `search/mcts.py` becomes a pure UCT implementation accepting an inference callable — not a model class. `search/self_play.py` contains the game loop + NPZ writing. This decouples search from the NN architecture, enabling ONNX inference, compiled models, and legacy checkpoints to share the same search code.

**Scope:**
| Action | File | Details |
|---|---|---|
| Create | `search/__init__.py` | Package marker |
| Extract | `search/mcts.py` (~400 lines) | `UCT_search`, `UCT_search_with_batching`, `_evaluate_leaf_batch`, `UCTNode`, `DummyNode`, `MCTSProfiler`, `terminal_value`, `white_result_value` |
| Extract | `search/self_play.py` (~300 lines) | `MCTS_self_play`, batched inference orchestration, NPZ saving, Dirichlet decay logic |
| Move | `search/transposition.py` (~127 lines) | `EvalCache`, `TranspositionTable` — moved from root `transposition.py` |
| Update | `MCTS.py` | Becomes a thin re-export shim (`from search.mcts import *` + `from search.self_play import *`) |
| Update | External consumers | `pipeline.py`, `evaluation.py`, `arena.py`, `benchmark.py`, `generate_legacy_games.py`, `tests/*.py` — update imports |

**Context:** `MCTS.py` (962 lines) mixes 5 concerns:
- Pure UCT algorithm (expand, backpropagate, select_child)
- Inference orchestration (batched leaf evaluation, ONNX backend)
- Self-play game generation (game loop, NPZ output, sentinel files)
- Dirichlet noise scheduling (per-iteration decay)
- Config globals (23 module-level globals set by `load_settings()`)

The key design change: `search/mcts.py` accepts an **inference callable** `(board_tensor) -> (policy, value)` rather than a `ChessNet` object. This enables:
- ONNX inference backend without model import
- `torch.compile` wrapped models
- Legacy model checkpoints with different architectures
- Testing with mock inference functions

**Requirements:**
- **Pre:** Steps A1-A3 complete (config injection bridges, ChessNet parameterized, _legacy.py package split done)
- **Pre:** `utils.py` has `white_result_value()` (currently duplicated in MCTS.py:257 — switch to `from utils import white_result_value`)
- **Pre:** 22/22 core tests pass, ruff=0
- **Post:** `from search.mcts import UCT_search` works identically
- **Post:** `MCTS_self_play(net, worker_id, iteration)` unchanged from caller perspective
- **Post:** `transposition.py` removed from root, accessible as `search.transposition`
- **Post:** 22/22 core tests pass, ruff=0

**Dependencies:** Self-contained — no circular risk. `search/mcts.py` → `encoding.py`, `search/transposition.py`. `search/self_play.py` → `search/mcts.py`, `encoding.py`, `beta_chess.model.ChessNet` (for inference).

---

### A5: Slim pipeline.py (1129 → ~300 lines)

**Goal:** Reduce `pipeline.py` from a 1129-line mixed-concern file to a thin orchestrator that only does: parse CLI → load config → dispatch iteration loop → wait. All orchestration logic (Stockfish gen, MCTS spawn, training call, evaluation gate, startup banner) becomes function calls in dedicated modules, not inline code.

**Scope:**
| Action | File | Details |
|---|---|---|
| Extract | `pipeline.py` → `tools/startup.py` | `print_startup_banner()` (lines 802-866) |
| Extract | `pipeline.py` → `tools/sf_runner.py` | `run_stockfish_generation()`, `_compute_stockfish_games()`, `_compute_stockfish_depth()`, `_compute_mcts_games()` (lines 190-348) |
| Extract | `pipeline.py` → `tools/checkpoint_util.py` | `checkpoint_path()`, `ensure_checkpoint()` (lines 163-207) |
| Extract | `pipeline.py` → `data_generation/solved_val.py` | `ensure_solved_val_data()`, `evaluate_endgame_accuracy()`, `_sample_rows_from_solved_npz()` |
| Keep | `pipeline.py` | `main()` — CLI parsing + iteration loop + `_handle_interrupt()` — target ~300 lines |
| Keep | `pipeline.py` | `run_MCTS()`, `run_net_training()`, `apply_promotion_gate()` — these are orchestration dispatchers, not inline code |

**Context:** `pipeline.py` (1129 lines) mixes:
- CLI argument parsing (lines 860-926)
- Stockfish game generation orchestration (~200 lines)
- MCTS self-play spawning (~100 lines)
- Training orchestration (~100 lines)
- Evaluation gate orchestration (~100 lines)
- Checkpoint path management (~50 lines)
- Startup banner (~70 lines)
- Signal handling (~30 lines)

After extraction, `pipeline.py:main()` becomes:
```python
def main():
    cfg = load_config()
    args = parse_args(cfg)
    for iteration in range(args.start_iter, cfg.general.num_iterations):
        generate_stockfish_data(cfg, iteration)
        run_mcts_self_play(cfg, iteration)
        train(cfg, iteration)
        if evaluate_promotion(cfg, iteration):
            promote_model(cfg, iteration)
```

**Requirements:**
- **Pre:** Steps A1-A4 complete (all functions accept cfg parameter, MCTS is extracted)
- **Pre:** `run_net_training()` already accepts `cfg=None` (done in Step 1.6)
- **Pre:** `run_stockfish_generation()` is usable as a standalone function call
- **Post:** `pipeline.py` is at most 400 lines, with no inline data generation or training logic
- **Post:** All extracted functions accessible from their new locations
- **Post:** 22/22 core tests pass (test_core imports test via subprocess, validates pipeline startup)
- **Post:** `ruff` check = 0, format = clean

**Dependencies:** Blocked by A4 (MCTS split). Parallelizable with A6 (package creation).

---

### A6: Create data_generation/, evaluation/, tools/ Packages

**Goal:** Group standalone scripts and modules into their logical packages per the target architecture. Each package has `__init__.py` and is importable.

**Scope:**

**`data_generation/` package:**
| Current File | → New Location |
|---|---|
| `generate_stockfish_data.py` | `data_generation/stockfish.py` |
| `human_import.py` + `filter_dataset.py` | `data_generation/lichess_import.py` |
| `create_solved_shards.py` | `data_generation/solved_endgames.py` |
| `create_opening_book.py` | `data_generation/opening_book.py` |
| `generate_legacy_games.py` | `data_generation/legacy_games.py` |
| `import_variantsbot_games.py` | `data_generation/variantsbot_import.py` |
| `book_starts.py` + `create_book_starts.py` | `data_generation/book_starts.py` |
| From pipeline.py extraction: `sf_runner.py` | `data_generation/sf_runner.py` |

**`evaluation/` package:**
| Current File | → New Location |
|---|---|
| `arena.py` | `evaluation/arena.py` |
| `evaluation.py` (SPRT gate) | `evaluation/promotion.py` |
| `benchmark.py` | `evaluation/benchmarking.py` |

**`tools/` package (cleanup existing):**
| Current File | → New Location |
|---|---|
| `audit.py` | `tools/audit.py` |
| `onnx_export.py` | `tools/onnx_export.py` |
| `_gen_one_sf_game.py` | `tools/gen_one_sf_game.py` |
| `_verify_pgn.py` | `tools/verify_pgn.py` |

**Requirements:**
- **Pre:** All scripts are self-contained (no global-state coupling to pipeline.py's namespace)
- **Pre:** `generate_legacy_games.py` already uses `config.load_config()` (done in Step 1.5)
- **Pre:** `book_starts.py` already uses `config.load_config()` (done in Step 1.7)
- **Post:** All scripts runnable as standalone (`python -m data_generation.stockfish`)
- **Post:** All modules importable (`from data_generation.stockfish import worker_generate`)
- **Post:** `pyproject.toml` scripts updated to reflect new package paths

**Dependencies:** Blocked by A5 (pipeline slim) — pipeline.py's extracted functions land here. Can otherwise run in parallel with A4.

---

### A7: Fix Imports & Remove sys.path Hacks

**Goal:** The project becomes fully importable as a Python package. No file uses `sys.path.insert()` or `os.chdir()` for imports. Tests run from any directory.

**Scope:**
| Action | File | Details |
|---|---|---|
| Fix | `tests/test_models.py` | Already done — `sys.path.insert` removed in Step 2. `os.chdir()` kept for `settings.json` |
| Fix | `generate_stockfish_data.py` | Has `sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))` at line 40 — remove when extracted to package |
| Add | `tests/__init__.py` | Makes tests a proper package |
| Add | `tests/conftest.py` | pytest-style fixture for temporary working directory, avoiding `os.chdir()` |
| Update | `pyproject.toml` | Add `tests` to package find patterns |

**Requirements:**
- **Pre:** Steps A1-A6 complete
- **Post:** `python -m pytest tests/` works from any working directory
- **Post:** No file contains `sys.path.insert` or `sys.path.append`
- **Post:** `os.chdir()` removed from test_models.py (replaced by conftest fixture)

**Dependencies:** Blocked by A4-A6.

---

## Priority B: Stockfish Game Generation Performance (~20-35% throughput gain)

Seven concrete fixes to eliminate the 30-50% overhead in game generation, ranked by impact vs effort:

| # | Fix | Effort | Gain | Risk |
|---|-----|--------|------|------|
| 1 | Replace raw subprocess with `chess.engine.SimpleEngine` (eliminates busy-polling) | Medium | 10-15% | Low |
| 2 | Use incremental UCI position updates (eliminates `board.fen()` per move) | Low | 3-5% | Low |
| 3 | Switch `np.savez_compressed` → `np.savez` (no zlib on float32 data) | Trivial | 5-10% | Zero |
| 4 | Pre-allocate `encode_board` array (eliminates per-move allocation) | Trivial | 1-3% | Zero |
| 5 | Remove redundant checkpoint JSON writes | Trivial | <1% | Low |
| 6 | Remove redundant `os.makedirs` on every shard write | Trivial | <1% | Zero |
| 7 | Pre-allocate shard output arrays (avoid list→np.array) | Low | 1-2% | Low |

**Caveat:** These fix overhead, not Stockfish search time (which is 50-70% of runtime — and that's the value being generated). The goal is to eliminate wasted cycles.

### B1: Replace Raw Subprocess with chess.engine.SimpleEngine

**Goal:** Eliminate the busy-polling `read_until()` loop (which does `time.sleep(0.001)` on empty reads and decodes 30+ info lines per move) by using python-chess's built-in async UCI protocol bridge.

**Scope:**
| File | Change |
|---|---|
| `generate_stockfish_data.py` (~line 35-70) | Replace `subprocess.Popen` + `read_until()` with `chess.engine.SimpleEngine.popen_uci()` |
| Same file | Replace manual `send_command(proc, f"position fen {fen}")` + `send_command(proc, f"go depth {depth}")` with `engine.play(board, chess.engine.Limit(depth=depth))` |

**Context:** The current busy-poll loop (`while time.time() - start < timeout: line = proc.stdout.readline(); if not line: time.sleep(0.001); if keyword in line: return`) wastes 10-15% of per-move time. python-chess's `SimpleEngine` uses proper event-driven I/O. Bonus: Stockfish info lines are parsed into structured objects (score, depth, nodes) that can be logged for diagnostics instead of being discarded.

**Requirements:**
- **Pre:** `python-chess>=1.999` already in `pyproject.toml` (includes `chess.engine`)
- **Pre:** Fairy-Stockfish engine binary exists and supports UCI protocol
- **Post:** Per-move overhead reduced by 10-15%
- **Post:** `engine.play()` returns a `chess.engine.PlayResult` with structured info
- **Post:** Worker startup time unchanged (engine initialization is one-time)

**Dependencies:** None — pure replacement of subprocess I/O. No other files affected.

**Estimated gain:** 10-15% reduction in per-move overhead.

---

### B2: Incremental UCI Position Updates

**Goal:** Eliminate `board.fen()` string allocation + serialization on every move by sending incremental `moves` to Stockfish instead of full FEN strings.

**Scope:**
| File | Change |
|---|---|
| `generate_stockfish_data.py` (~line 148-149) | Accumulate UCI move strings: `move_list = []` at game start, `move_list.append(bestmove)` after each move |
| Same file | Replace `f"position fen {fen}"` with `f"position startpos moves {' '.join(move_list)}"` |

**Context:** Stockfish internally tracks board state — the FEN string is parsed back to internal state anyway. `position startpos moves e2e4 d7d5 c4d5` is the natural UCI API and avoids the `board.fen()` call entirely (which serializes the entire board to string every move).

**Requirements:**
- **Pre:** `board.push(chess.Move.from_uci(bestmove))` already called (line 152 in current code) — move history maintained locally
- **Post:** No `board.fen()` calls in the worker hot loop
- **Post:** Stockfish receives `position startpos moves ...` instead of `position fen ...`
- **Post:** Identical game output (same moves generated)

**Dependencies:** Can be done independently or combined with B1. If combined with B1, the UCI commands are sent via `engine.play(board, limit)` which handles this internally.

**Estimated gain:** 3-5% reduction.

---

### B3: Switch np.savez_compressed → np.savez

**Goal:** Eliminate zlib compression on float32 data that barely compresses (typically <5% ratio) but costs significant CPU in `_write_shard()`.

**Scope:**
| File | Line | Change |
|---|---|---|
| `generate_stockfish_data.py` | ~296 (in `_write_shard`) | `np.savez_compressed(path, ...)` → `np.savez(path, ...)` |

**Context:** Each board tensor is `8 × 8 × 16 × 4 bytes = 512 bytes` of float32 data. DEFLATE compression on random float32 achieves <5% compression ratio. The CPU cost of zlib dominates any disk savings. For 8000 games × 40 positions = 320,000 positions = 160MB uncompressed — disk space is not the bottleneck.

**Requirements:**
- **Post:** Output `.npz` files use `ZIP_STORED` (no compression)
- **Post:** No change to downstream consumers (they use `np.load()` which handles both compressed and uncompressed)

**Dependencies:** None.

**Estimated gain:** 5-10% reduction in `_write_shard` time.

---

### B4: Pre-Allocate encode_board Array

**Goal:** Eliminate per-move `np.zeros((8,8,16))` allocations by reusing a pre-allocated array.

**Scope:**
| File | Line | Change |
|---|---|---|
| `encoding.py` | ~33-75 | Add optional `out` parameter to `encode_board(board, out=None)` — if provided, writes into the pre-allocated array instead of creating a new one |
| `generate_stockfish_data.py` | ~183 | Allocate `encoded_state = np.zeros((8, 8, 16), dtype=np.float32)` once per worker loop, call `encoded_state.fill(0)` then `encode_board(board, out=encoded_state)` per move |

**Context:** `encode_board` allocates a new `np.zeros((8,8,16))` array every call. Called once per move — 80 moves × 8000 games = 640,000 calls per worker. Saves thousands of allocations.

**Requirements:**
- **Pre:** `encode_board` currently returns a new array — add backwards-compatible `out=None` parameter
- **Post:** `encode_board(board)` with no args works identically (backwards compat)
- **Post:** `encode_board(board, out=arr)` writes into pre-allocated array
- **Post:** No change to encoding behavior

**Dependencies:** Encoding change affects all callers — verify that no caller expects a fresh array per call (all current callers store results into a growing list, so they effectively copy anyway).

**Estimated gain:** 1-3%.

---

### B5-B7: Minor Cleanups (apply as batch)

These three fixes are trivial (<1 line each, <1% gain each) and should be applied together:

**B5 — Remove redundant checkpoint JSON writes** (`generate_stockfish_data.py` ~225-243):
Every 100 games, both an NPZ shard AND a JSON checkpoint are written. The checkpoint info (`game_num`, `shard_idx`) is modest — either write only the JSON (flush to shard at game completion) or write the shard only (reconstruct from filenames on resume).

**B6 — Remove redundant os.makedirs on every shard write** (`generate_stockfish_data.py` ~291):
`os.makedirs(output_dir, exist_ok=True)` is called in `_write_shard()`, which runs every 100 games and every 1000 positions. The directory exists after the first call. Move to worker initialization.

**B7 — Pre-allocate shard output arrays** (`generate_stockfish_data.py` ~283-306):
Current: `states = np.array([r["state"] for r in rows], dtype=np.float32).transpose(0, 3, 1, 2)` — builds intermediate Python list of arrays, double-transposes. Replace with: `states = np.empty((n, 16, 8, 8), dtype=np.float32)` and direct assignment per row.

**Requirements (for B5-B7):**
- **Pre:** All workers follow the same checkpoint pattern
- **Post:** No change to game output or shard format
- **Post:** `ruff` check = 0

**Dependencies:** None — all three are independent of each other and of B1-B4.

---

## Priority C: Caching & Performance (Tiered)

Full analysis in [ARCHITECTURE.md](ARCHITECTURE.md). Implementation order:

### C1 Tier 1 — Zero-RAM, Instant (apply as a batch)

**Scope:** Three single-file changes with zero additional RAM cost.

| # | Change | File | Gain | Context |
|---|--------|------|------|---------|
| 1 | Fix TT depth tracking | `transposition.py:store()` | Better cache hit rate | `depth` is currently always stored as 0, making eviction arbitrary. Track actual tree depth for correct depth-preferred LRU |
| 2 | `persistent_workers=True` on DataLoaders | `beta_chess/_legacy.py` → `train()` | ~5-10% faster epoch transitions | Currently workers are re-spawned every epoch. Set `persistent_workers=True` (requires `num_workers > 0`) |
| 3 | Pre-transpose state tensors at save time | `MCTS.py` → `MCTS_self_play()` (NPZ write) | ~3-5% faster data loading | Currently states saved as `(8,8,16)` and transposed to `(16,8,8)` at load time. Transpose once at save |

**Goal:** Quick wins that improve training throughput by 10-20% with zero risk and trivial effort.

**Requirements:**
- **Pre (C1.1):** `transposition.py` has `depth` parameter in `store()` but always passes 0
- **Pre (C1.2):** `train()` uses `num_workers` parameter — add `persistent_workers=nw > 0`
- **Pre (C1.3):** State tensors already transposed in `BoardData.__getitem__()` (line 397 of data_loader.py)
- **Post:** No change to training behavior, only performance

**Dependencies:** None — all three are independent.

---

### C2 Tier 2 — Small RAM, High Impact

**Scope:** Two changes requiring modest per-worker RAM but delivering significant inference savings.

**C2.1 — Cross-move TT persistence (15-30% fewer NN inferences/game):**
| File | Change |
|---|---|
| `search/mcts.py` | After each move, prune TT (remove positions no longer reachable) and carry the pruned TT forward to the next root. Instead of creating a fresh TT per search. |

**Context:** Currently a new `TranspositionTable` (1M entries) is created for every search (every move). Positions from previous searches that remain reachable from the new board position could be reused. The TT is pruned to remove now-unreachable positions, keeping memory bounded.

**C2.2 — Encoding cache (10-20% faster leaf preparation):**
| File | Change |
|---|---|
| `search/self_play.py` | Add FEN-based cache: `{fen: (encoded_board_tensor, legal_action_indices)}` with LRU eviction (~65K entries, ~66MB/worker) |

**Context:** `encode_board()` + `generate_legal_captures()` + action encoding is called for every leaf node. The same positions appear multiple times within a single game (via transpositions) and across games (via the opening book). Caching at the FEN level avoids repeated encoding work.

**Requirements:**
- **Pre:** `search/` package extracted (A4 complete) — both changes require clean module boundaries
- **Pre:** C2.1 requires accurate TT depth tracking (C1.1)
- **Post:** No change to search quality (encoding is deterministic, cache hit is identical to recompute)

**Dependencies:** C2.1 depends on C1.1 (TT depth tracking). C2.2 is independent.

---

### C3 Tier 3 — Interprocess Sharing (High Complexity)

**Goal:** Share a single TranspositionTable across all MCTS workers via `multiprocessing.Array` or `mmap`, eliminating redundant NN evaluations when multiple workers encounter the same position.

**Scope:**
| File | Change |
|---|---|
| `search/transposition.py` | Add `SharedTranspositionTable` class backed by `multiprocessing.Array` with atomic locks for slot updates |
| `pipeline.py` | Initialize shared TT once, pass to all MCTS workers |

**Context:** 4 self-play workers concurrently searching from the same opening book will encounter many identical positions within the first 2-8 plies. A shared TT eliminates duplicate NN evaluations across workers. At 25-40% fewer total inferences across 4 workers, this is equivalent to adding a 5th worker for free.

**Requirements:**
- **Pre:** C1.1 and C2.1 complete (TT depth tracking + cross-move persistence)
- **Pre:** `multiprocessing` spawn context compatible with shared memory
- **Post:** Each worker sees TT entries from other workers
- **Post:** No deadlocks (atomic operations, no locks needed for reads)

**Dependencies:** C1.1 → C2.1 → C3. Sequential chain.

**Estimated gain:** 25-40% fewer total NN inferences across workers. RAM: ~900MB for shared TT (1M entries).

---

## Priority D: Diagnostics & Measurement

1. Add per-step timing instrumentation to training loop (data_load / forward / backward / optimizer ms)
2. Track value head accuracy on held-out known-outcome positions
3. Plot loss-vs-iteration to determine convergence vs plateau
4. Measure MCTS `deepcopy(board)` overhead — if confirmed dominant, fix

### Bottleneck Hypotheses to Test

| Suspected Bottleneck | Test | Signal if True |
|---------------------|------|---------------|
| Data diversity | Double Stockfish games; does loss drop? | Model overfits on existing data |
| Model capacity | Try 20 blocks; does validation improve? | Policy accuracy increases |
| Encoding richness | Add pin/promotion planes; stronger endgames? | Blunders decrease in specific positions |
| Training convergence | Plot loss trend; still dropping? | Haven't converged → train longer |
| MCTS throughput | Profile `UCT_search`; deepcopy dominant? | Reduce copy overhead |
| Hyperparameter sensitivity | Sweep LR; best-LR better? | Need scheduler tuning |

---

## Priority D2: Config Injection Cleanup (Complete Step 1)

**Goal:** Finish the work that Step 1 (Config Injection) started. Currently `load_settings()` bridges to `config.load_config()` but module-level globals still exist as transitional shims. Train() still reads 40+ globals directly. Convert all remaining global reads to parameterized config access, then delete the globals.

**Scope:**
| Sub-step | Files | What |
|---|---|---|
| D2.1 | `beta_chess/_legacy.py`: convert `train()` internal code | Replace all 40+ global reads (`LEARNING_RATE`, `BATCH_SIZE`, `DEVICE`, `PATIENCE`, etc.) with `cfg.training.*` access. Already has `cfg=None` param — just use it internally |
| D2.2 | `MCTS.py`: add `cfg` param to `UCT_search()`, `MCTS_self_play()` | Pass MCTS config (`C_PUCT`, `FPU_REDUCTION`, `DIRICHLET_ALPHA`, etc.) as parameters. Already has `cfg` via `load_settings()` bridge — make it explicit |
| D2.3 | Delete 55 config globals from `_legacy.py` | Lines 27-96: `NUM_RESIDUAL_BLOCKS`, `CONV_CHANNELS`, `SOURCE_WEIGHTS`, etc. Remove after all consumers use cfg |
| D2.4 | Delete `load_settings()` functions | `_legacy.py`, `MCTS.py`, `pipeline.py` — all 4 stubs deleted. `load_config()` is the single source of truth |
| D2.5 | Switch `white_result_value()` in remaining files | `MCTS.py:257`, `human_import.py:25`, `generate_stockfish_data.py:44` — replace local copies with `from utils import white_result_value` |

**Context:** Step 1.6 added `cfg=None` to `train()`, `load_external_training_rows()`, `_check_watchdog()`, `get_device()`, `run_net_training()`. But `train()` only uses cfg for the initial config load — the function body still reads module globals directly (e.g., `LEARNING_RATE`, `BATCH_SIZE`, `DEVICE`). D2.1 makes train() actually use the `cfg` parameter internally. This is the final piece that unlocks extracting `train()` from `_legacy.py`.

**Requirements:**
- **Pre:** All 7 sub-modules extracted (Phase 3 complete)
- **Pre:** `config.py` filters unknown JSON keys (`_filter_for_dataclass`)
- **Pre:** `ChessNet.__init__` accepts architecture params
- **Post:** No module-level config globals in any file
- **Post:** `load_config()` is the only way to read `settings.json`
- **Post:** `train(net, dataset, iteration, cfg=cfg)` — cfg is used internally
- **Post:** 22/22 core tests pass, ruff=0

**Dependencies:** Blocker for extracting `train()` from `_legacy.py`. Also needed for B1-B7 (Stockfish fixes need clean config access). Relatively independent of A4-A7.

---

## Priority E: Future Work

1. Full board symmetry augmentation (D4 group — 8 symmetries, not just LR flip)
2. Expand solved endgames beyond 3-piece (Syzygy tablebase probing)
3. Distributed self-play (multi-machine)
4. C++/Rust hot-path rewrite (movegen, MCTS traversal — only if profiling confirms)
5. Progressive network growth (net2net — start small, grow during training)

---

## Immediate Next Edits (Current Coding Pass)

### ✅ Completed
- ~~Code restructuring: utils.py → config.py → split beta_chess.py~~ **(done — 7 modules extracted)**
- ~~CI/CD: GitHub Actions, pre-commit hooks, Dockerfile~~ **(done)**
- ~~Config injection: 4 load_settings() bridges, cfg params on 6 functions~~ **(done)**
- ~~Package rename: beta_chess.py → beta_chess/ package~~ **(done)**

### 🔲 Next — Config Injection Cleanup (Priority D2)
1. **Convert train() to use cfg internally** — D2.1 (enables moving train() out of _legacy)
2. **Add cfg param to MCTS functions** — D2.2
3. **Delete config globals** — D2.3 (55 globals removed)
4. **Delete load_settings()** — D2.4 (all 4 stubs)
5. **Switch white_result_value()** — D2.5 (3 remaining files → utils.py)

### 🔲 Then — Complete Restructuring (Priority A4-A7)
1. **Split MCTS.py** → `search/mcts.py` + `search/self_play.py` (A4)
2. **Slim pipeline.py** (A5)
3. **Create packages** `data_generation/`, `evaluation/` (A6)
4. **Fix imports** — remove remaining sys.path hacks (A7)

### 🔲 Then — Performance
1. **Stockfish fixes** B1-B7 (~20-35% throughput)
2. **Tier 1 caching** — TT depth → persistent workers → pre-transpose
3. **Diagnostics** — per-step timing → value accuracy tracking → convergence chart
