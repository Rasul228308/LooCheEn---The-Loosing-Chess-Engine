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

### Fixed

| # | Bug | Fix |
|---|-----|-----|
| 1 | Root Dirichlet noise in arena/evaluation | Separate `search_mode` parameter |
| 2 | Best checkpoint overwritten by final | Separate save paths |
| 3 | Current iteration data duplicated | Deduplication + iteration filtering |
| 4 | Off-by-one in iteration range | Clarified semantics |
| 5 | Same leaf evaluated multiple times in batch | Leaf deduplication |
| 6 | Arena doesn't discover new checkpoints | Always discovers new files |
| 7 | No source-aware sample weighting | Per-source weights + quotas |
| 8 | No promotion gate | `evaluation.py promotion_gate` |
| A | Early stopping counter burned on non-validation epochs | Counter only increments on validation |
| B | CUDA sync storm in validation loop | GPU-side tensor accumulation (780× fewer syncs) |

### Open

| # | Bug | Priority | Notes |
|---|-----|----------|-------|
| 6 | Frequent `copy.deepcopy(board)` in MCTS | High | Major bottleneck — requires profiling to confirm |
| 8 | Requirements unpinned | Low | `pyproject.toml` has bounds, but no lock file |
| — | `white_result_value()` duplicated in 3 files | Medium | Part of code restructuring |
| — | `load_settings()` duplicated in 5 files | Medium | Part of code restructuring |
| — | No `__init__.py` — not importable as package | Medium | Part of code restructuring |

---

## Priority A: Codebase Restructuring (Highest Priority)

The current monolithic structure is the single biggest friction point. Three files (`beta_chess.py` ~2100 lines, `pipeline.py` ~1100 lines, `MCTS.py` ~1000 lines) each mix 5-8 responsibilities. This imposes a "development velocity tax" on every edit.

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

1. **Create `utils.py`** — centralize `white_result_value()` (deleted from 3 source files), hardcoded paths (`SETTINGS_PATH`, `MODEL_DATA_DIR`, `DATASETS_DIR`, `ENGINE_PATH`), `get_project_root()` helper
2. **Create `beta_chess/config.py`** — single `load_config()` returning a typed config object, called exactly once by `pipeline.py`, all modules receive config via parameter injection. Delete 5 duplicate `load_settings()` calls
3. **Split `beta_chess.py`** — extract `model.py` (pure architecture), `loss.py`, `data_loader.py`, `curriculum.py`, `trainer.py`, `checkpoint.py`, `diagnostics.py`. Re-export all from `__init__.py`
4. **Split `MCTS.py`** — extract `search/mcts.py` (pure UCT, takes inference callable) and `search/self_play.py` (game loop + NPZ saving)
5. **Slim `pipeline.py`** — CLI args → load config → dispatch subprocesses → wait. All orchestration becomes function calls
6. **Create packages** — `data_generation/`, `evaluation/`, `tools/` with `__init__.py`
7. **Fix imports** — add `__init__.py` everywhere, fix test imports (remove `sys.path` hacks)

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

---

## Priority C: Caching & Performance (Tiered)

Full analysis in [ARCHITECTURE.md](ARCHITECTURE.md). Implementation order:

### Tier 1 — Zero-RAM, Instant (apply as a batch)

| Change | Gain |
|--------|------|
| Fix TT depth tracking (always stored as 0 — eviction is arbitrary) | Better cache hit rate |
| `persistent_workers=True` on DataLoaders | ~5-10% faster epoch transitions |
| Pre-transpose state tensors at save time `(8,8,16)` → `(16,8,8)` | ~3-5% faster data loading |

### Tier 2 — Small RAM, High Impact

| Change | Gain | RAM |
|--------|------|-----|
| Cross-move TT persistence | 15-30% fewer NN inferences/game | 0 net (pruning caps growth) |
| Encoding cache (FEN → tensor + actions) | 10-20% faster leaf preparation | ~66MB/worker |

### Tier 3 — Interprocess Sharing (High Complexity)

| Change | Gain | RAM Savings |
|--------|------|-------------|
| Shared TT across MCTS workers | 25-40% fewer total NN inferences | ~900MB |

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

## Priority E: Future Work

1. Full board symmetry augmentation (D4 group — 8 symmetries, not just LR flip)
2. Expand solved endgames beyond 3-piece (Syzygy tablebase probing)
3. Distributed self-play (multi-machine)
4. C++/Rust hot-path rewrite (movegen, MCTS traversal — only if profiling confirms)
5. Progressive network growth (net2net — start small, grow during training)

---

## Immediate Next Edits (Current Coding Pass)

1. **Code restructuring** — utils.py → config.py → split beta_chess.py → split MCTS.py → slim pipeline.py → create packages → fix imports
2. **Stockfish fixes** — chess.engine bridge → incremental UCI → savez → pre-allocate → cleanup
3. **Tier 1 caching** — TT depth → persistent workers → pre-transpose
4. **Diagnostics** — per-step timing → value accuracy tracking → convergence chart
