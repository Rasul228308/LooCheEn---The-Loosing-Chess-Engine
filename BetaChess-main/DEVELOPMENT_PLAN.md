# BetaChess Development Plan

This document is the working guideline for future repo edits. It combines the LC0 comparison, local architecture review, lower-level rewrite assessment, known limitations, expected outputs, and the proposed opening-book/Lichess data strategy.

---

## [URGENT] Architecture Overhaul: Codebase Restructuring

**Priority: HIGHEST** — The current codebase organization is the single biggest friction point for future development. Every edit requires navigating files of 1,000–2,000 lines with 5–7 mixed responsibilities. This section provides the complete restructuring blueprint.

### Current State: The Problem

The codebase consists of 23 `.py` files totaling ~9,638 lines. Three files dominate:

| File | Lines | Responsibilities Mixed |
|------|-------|----------------------|
| `beta_chess.py` | 2,084 | Model architecture, training loop, data loading, curriculum scheduling, checkpoint I/O, config parsing, memory diagnostics, watchdog, loss computation (7+ concerns) |
| `pipeline.py` | 1,004 | CLI parsing, checkpoint management, Stockfish generation orchestration, MCTS spawning, training orchestration, evaluation gate, startup banner, settings (8+ concerns) |
| `MCTS.py` | 987 | Tree search, self-play game generation, batched inference, NPZ saving, profiling (5 concerns) |

### Architectural Smells (Evidence of Coupling)

1. **Settings parsed 5 times from the same JSON file** — `beta_chess.py`, `MCTS.py`, `pipeline.py`, and `book_starts.py` all independently call their own `load_settings()` with copy-pasted boilerplate reading `settings.json`. The `_settings_loaded` guard pattern is duplicated verbatim across all modules.

2. **Monkey-patching of module globals** — `pipeline.py:853-858` directly mutates `beta_chess._FORCE_NUM_WORKERS`, `beta_chess.MAX_TRAIN_POSITIONS`, `beta_chess.PROFILE_RESOURCES`, etc. instead of passing configuration through function parameters. `generate_legacy_games.py:21-40` saves/restores `beta_chess` architecture globals to temporarily change model shape — a fragile pattern that will silently break if variable names change.

3. **Private-function naming violations** — Functions prefixed with `_` (Python private convention) like `_iter_shard_files`, `_load_training_shard`, `_coerce_dataset_rows` are defined in `beta_chess.py` but imported and used by `pipeline.py`. These are actually public API of a module that doesn't formally exist yet.

4. **No `__init__.py` files exist anywhere** — The project is not importable as a package. `tests/test_models.py:4-5` uses manual `sys.path` and `os.chdir()` hacks to make imports work.

5. **Duplicated utilities across files** — `white_result_value()` is defined identically in 3 files (`MCTS.py:257`, `human_import.py:25`, `generate_stockfish_data.py:44`). Hardcoded paths like `"settings.json"`, `"model_data/"`, `"datasets/"`, `"engines/fairy-stockfish.exe"` are repeated across multiple modules.

6. **Inter-module coupling without explicit interfaces** — `MCTS.py` imports only `get_device` from `beta_chess`, but its functions require a `ChessNet`-compatible object passed as argument. The interface contract is implicit and undocumented.

### Target Architecture: The Proposed Split

Following the "one file = one responsibility" principle used by PyTorch, LC0, and Stockfish:

```
BetaChess-main/
│
├── beta_chess/                          # Core package (was: beta_chess.py 2084 lines)
│   ├── __init__.py                      # Re-exports public API
│   ├── config.py                        # Single settings.json loader (replaces 5 duplicates)
│   ├── model.py                         # ChessNet, ResBlock, ConvBlock, SqueezeExcitation, OutBlock (~200)
│   ├── loss.py                          # ChessLoss + WDL/Q/MovesLeft losses (~100)
│   ├── data_loader.py                   # BoardData, SourceQuotaBatchSampler, iter_shard_files, load_training_shard (~300)
│   ├── curriculum.py                    # Phase transitions, source weights, cap logic (~200)
│   ├── trainer.py                       # train() function, grad accumulation, profiling (~400)
│   ├── checkpoint.py                    # save/load model checkpoint helpers (~100)
│   └── diagnostics.py                   # Memory watchdog, crash detection (~150)
│
├── search/                              # Search package (was: MCTS.py 987 lines + transposition.py)
│   ├── __init__.py
│   ├── mcts.py                          # UCT_search, expand, backpropagate, select_child (~400)
│   ├── self_play.py                     # MCTS_self_play, batched inference orchestration (~300)
│   └── transposition.py                # EvalCache (moved from root, ~127)
│
├── data_generation/                     # All data scripts in one place
│   ├── __init__.py
│   ├── stockfish.py                     # generate_stockfish_data.py (~385)
│   ├── lichess_import.py                # human_import.py + filter_dataset.py (~687)
│   ├── solved_endgames.py               # create_solved_shards.py (~424)
│   ├── opening_book.py                  # create_opening_book.py (~336)
│   ├── legacy_games.py                  # generate_legacy_games.py (~146)
│   ├── variantsbot_import.py            # import_variantsbot_games.py (~461)
│   └── book_starts.py                   # book_starts.py + create_book_starts.py (~221)
│
├── evaluation/
│   ├── __init__.py
│   ├── arena.py                         # Model-vs-model play + PGN generation (~152)
│   ├── promotion.py                     # SPRT + promotion gate logic (~200)
│   └── benchmarking.py                  # benchmark.py (~334)
│
├── tools/
│   ├── __init__.py
│   ├── onnx_export.py                   # (~113)
│   ├── audit.py                         # (~858)
│   ├── _gen_one_sf_game.py             # (~111)
│   └── _verify_pgn.py                  # (~32)
│
├── encoding.py                          # Unchanged — already clean (~306)
├── utils.py                             # NEW — shared: white_result_value, path helpers, constants
├── pipeline.py                          # Slim orchestrator (~300, down from 1004) — only CLI + dispatch
│
├── tests/
│   ├── test_core.py
│   └── test_models.py
│
├── settings.json
├── requirements.txt                     # Pinned dependencies
└── README.md
```

### Implementation Order (within this urgent block)

#### Step 1: Create `utils.py` and centralize duplicates
- Move `white_result_value()` here (deleted from 3 source files).
- Centralize hardcoded paths: `SETTINGS_PATH`, `MODEL_DATA_DIR`, `DATASETS_DIR`, `ENGINE_PATH`.
- Add `get_project_root()` helper.

#### Step 2: Create `beta_chess/config.py` — Single Config Loader
- Parse `settings.json` once, produce a typed config object (dataclass or SimpleNamespace).
- Export `load_config()` — called exactly once by `pipeline.py` at startup.
- All other modules receive config via parameter injection, not global mutation.
- Delete the 4 duplicate `load_settings()` from `MCTS.py`, `book_starts.py`, pipeline settings, legacy settings.

#### Step 3: Split `beta_chess.py` into the `beta_chess/` package
- Extract `model.py` first (pure architecture, no dependencies on training).
- Extract `loss.py` (depends only on PyTorch).
- Extract `data_loader.py` (depends on model, encoding, config).
- Extract `curriculum.py` (depends on config).
- Extract `trainer.py` (depends on model, loss, data_loader, checkpoint).
- Extract `checkpoint.py` and `diagnostics.py`.
- `beta_chess/__init__.py` re-exports: `ChessNet`, `train`, `load_model_checkpoint`, `save_model_checkpoint`, etc.

#### Step 4: Split `MCTS.py` and `pipeline.py`
- Extract `search/mcts.py` (pure UCT algorithm — takes an inference callable, not a model class).
- Extract `search/self_play.py` (game loop + NPZ saving).
- Slim `pipeline.py` to: CLI args → load config → dispatch subprocesses → wait.
- All orchestration logic (Stockfish gen, MCTS spawn, training call, eval gate) becomes function calls, not inline code.

#### Step 5: Extract `data_generation/` and `evaluation/` packages
- Group all standalone generation scripts.
- Split `evaluation.py` into `arena.py` (play) and `promotion.py` (gate).

#### Step 6: Fix imports and tests
- Add `__init__.py` everywhere — the project becomes `import beta_chess` not `sys.path.append(".")`.
- Update test imports to use the package structure.
- Run full test suite.

### Migration Strategy: Incremental, Not Big Bang

Do NOT attempt to move everything at once. Each step:
1. Create new file/module.
2. Copy-paste the relevant code from old location.
3. Update imports in new module.
4. Update imports in ALL files that import from the old location.
5. Run tests to verify nothing broke.
6. Delete code from old location.

Crucially: maintain backward compatibility. The `beta_chess/__init__.py` should re-export the same symbols at the same import paths during the transition period, so old code still works while moving piece by piece.

### Risk Assessment

| Risk | Probability | Severity | Mitigation |
|------|------------|----------|------------|
| Import breakage during incremental move | High | Medium | Keep re-exports in old locations; run tests after every file move |
| Circular imports from new package structure | Low-Medium | High | Strict dependency direction: `config` ← `model` ← `loss` ← `data_loader` ← `trainer`. `pipeline` imports everything downstream. |
| Silent behavior change from config migration | Medium | Medium | Write a config integrity test: load old settings, load new config, assert equality for every key |
| Tests break due to import path changes | High | Low | Tests are the canary — fix them as you go, they confirm nothing broke |

---

## [URGENT] Stockfish Game Generation: Bottleneck Analysis & Fixes

**Priority: HIGH** — Stockfish game generation is a critical data source. The current implementation has 30-50% overhead beyond what Stockfish search itself requires. Fixing this directly increases training data throughput without changing model architecture or search quality.

### Where Time Goes Per Move (Breakdown)

| Component | % of Runtime | Description |
|-----------|-------------|-------------|
| **Stockfish actual search** (`go depth N`) | 50–70% | The engine computing the best move. At depth 12 with Antichess branching factor ~30, each move requires millions of node evaluations. At depth 18 (max, via `depth_ramp_step=3`), this grows exponentially. Unavoidable — this IS the value being generated. |
| **Text-mode subprocess I/O with busy-polling** | 10–15% | Per-move: serialize FEN string → write `position fen ...` to pipe → write `go depth N` → poll-read ~30 Stockfish info lines in a `while time.time()` loop with `time.sleep(0.001)` (`generate_stockfish_data.py:57-68`). Every line is text-decoded and then discarded (only `bestmove` is used). |
| **Per-move encoding** (`encode_board` + `encode_action`) | 5–10% | `encode_board` allocates new `np.zeros((8,8,16))` array every call, iterates `board.piece_map()`, calls `generate_legal_captures()` just to check for captures, computes en passant square. `encode_action` has a complex if/elif chain with bit-shifts. Called once per move — 80 moves × 8000 games = 640,000 calls. |
| **NPZ zlib compression** (`_write_shard`) | 5–10% | `np.savez_compressed` uses DEFLATE (zlib) compression. Each `float32` board is 512 bytes — compression ratio is negligible but CPU cost is real. Called every 1,000 positions AND every 100-game checkpoint (double-write). The `zipfile.ZipFile` with DEFLATE is CPU-intensive for data that barely compresses. |
| **Python-chess overhead** | 5–10% | `board.fen()` serializes the entire board to string every move. `board.is_game_over()` checks all terminal conditions. `board.generate_legal_captures()` instantiates a generator. All pure Python in python-chess. |

### The Hot Loop (Step-by-Step Critical Path)

For every move of every game in `worker_generate()` (`generate_stockfish_data.py:133-192`):

```
1. board.is_game_over()              — python-chess state check
2. board.fullmove_number > 160       — draw limit
3. side = board.turn                 — store side
4. fen = board.fen()                 — SERIALIZE to string (allocation + string construction)
5. send_command(proc, f"position fen {fen}")   — write to pipe + flush
6. send_command(proc, f"go depth {depth}")     — write to pipe + flush
7. read_until(proc, "bestmove", 60)  — BUSY-POLL: while loop reads ~30 info lines, text-decodes each, sleeps 1ms between empty reads
8. chess.Move.from_uci(bestmove)     — UCI string parse
9. move in board.legal_moves         — legality validation
10. encoding.encode_action(move, board)  — integer encoding via if/elif chain
11. encoding.encode_board(board)         — np.zeros alloc + piece_map iterate + capture check
12. board.push(move)                     — update state
```

### Concrete Fixes (Ranked by Impact vs Effort)

#### Fix 1: Replace Raw Subprocess with `chess.engine` (HIGH impact, MEDIUM effort)
**File:** `generate_stockfish_data.py:35-70`

python-chess includes a built-in async UCI protocol bridge (`chess.engine.SimpleEngine`) that handles proper event-driven I/O without busy-polling. This eliminates the `read_until` polling loop entirely and removes the `time.sleep(0.001)` spin-wait.

```python
# Current (polling):
proc = subprocess.Popen(..., text=True, bufsize=1)
def read_until(proc, keyword, timeout=30):
    while time.time() - start < timeout:
        line = proc.stdout.readline()
        if not line:
            time.sleep(0.001)        # busy-spin
            continue
        if keyword in line:
            return lines

# Proposed (async bridge):
import chess.engine
engine = chess.engine.SimpleEngine.popen_uci(engine_path)
engine.configure({"Threads": threads, "Hash": hash_mb})
result = engine.play(board, chess.engine.Limit(depth=depth))
bestmove = result.move
```

**Estimated gain:** 10-15% reduction in per-move overhead. The `chess.engine` module uses proper async I/O and avoids the busy-poll loop. Bonus: Stockfish info lines are parsed into structured objects (score, depth, nodes) that can be logged for diagnostics instead of being discarded.

#### Fix 2: Use Incremental UCI Position Updates (MEDIUM impact, LOW effort)
**File:** `generate_stockfish_data.py:148-149`

Instead of:
```
position fen rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1
go depth 12
```

Send incremental updates:
```
position startpos moves e2e4 d7d5 c4d5
```

This avoids `board.fen()` serialization entirely and lets Stockfish increment its internal board state (which it does anyway — the FEN string is parsed back internally). Accumulate move UCI strings in a list and join with spaces.

```python
# Within worker_generate:
move_list = []
while True:
    # Instead of: fen = board.fen(); send position fen {fen}
    command = f"position startpos moves {' '.join(move_list)}"
    send_command(proc, command)
    send_command(proc, f"go depth {depth}")
    # ... after getting bestmove ...
    move_list.append(bestmove)
    board.push(chess.Move.from_uci(bestmove))
```

**Estimated gain:** 3-5% reduction. Eliminates `board.fen()` string allocation + serialization on every move. Stockfish already stores `startpos` internally; sequential `moves` is the natural UCI API.

#### Fix 3: Disable NPZ Compression — `savez` instead of `savez_compressed` (MEDIUM impact, TRIVIAL effort)
**File:** `generate_stockfish_data.py:296`

Change:
```python
np.savez_compressed(path, states=states, ...)
```
To:
```python
np.savez(path, states=states, ...)
```

Rationale: Each board is `8 × 8 × 16 × 4 bytes = 512 bytes`. DEFLATE compression on random float32 data achieves <5% compression ratio. The CPU cost of zlib compression dominates any disk space savings. For 8000 games × 40 positions = 320,000 positions = 160MB uncompressed — disk space is not the bottleneck.

**Estimated gain:** 5-10% reduction in `_write_shard` time. NPZ writes become simple `zipfile.ZIP_STORED` (no compression).

#### Fix 4: Pre-Allocate `encode_board` Array (LOW-MEDIUM impact, TRIVIAL effort)
**File:** `encoding.py:33-75`

Allocate the numpy array once outside the move loop, zero it on reuse:

```python
# Worker-level allocation:
encoded_state = np.zeros((8, 8, 16), dtype=np.float32)

# Inside game loop, per move:
encoded_state.fill(0)
encode_board(board, out=encoded_state)
```

Modify `encode_board` to accept an optional `out` parameter. Saves thousands of `np.zeros()` allocations per worker per game.

**Estimated gain:** 1-3% reduction in per-move encoding overhead.

#### Fix 5: Remove Redundant Checkpoint JSON Writes (LOW impact, TRIVIAL effort)
**File:** `generate_stockfish_data.py:225-243`

Currently, every 100 games you write:
1. An NPZ shard (all accumulated positions)
2. A JSON checkpoint file (`_sf_worker_{id}_iter{iter}_ckpt.json`)

The checkpoint information (`game_num`, `shard_idx`, `total_positions`) is modest and the shard already represents durable progress. Either:
- Write the checkpoint JSON only (skip the intermediate shard write), flushing to shard at game completion, OR
- Write the shard only and reconstruct checkpoint state from shard filenames on resume.

**Estimated gain:** <1% overall since JSON writes are tiny, but simplifies the code path and eliminates one potential partial-write corruption point.

#### Fix 6: Remove `os.makedirs` on Every Shard Write (LOW impact, TRIVIAL effort)
**File:** `generate_stockfish_data.py:291`

`os.makedirs(output_dir, exist_ok=True)` is called in `_write_shard()`, which runs every 100 games and every 1000 positions. The directory exists after the first call. Move this to worker initialization.

#### Fix 7: Convert `list.append` + `np.array(list)` to Pre-Allocation in `_write_shard` (LOW-MEDIUM impact, LOW effort)
**File:** `generate_stockfish_data.py:283-306`

```python
# Current:
states = np.array([r["state"] for r in rows], dtype=np.float32).transpose(0, 3, 1, 2)

# Proposed:
n = len(rows)
states = np.empty((n, 16, 8, 8), dtype=np.float32)
for i, r in enumerate(rows):
    np.copyto(states[i], r["state"].T)  # transpose once, copy
```

Avoids building intermediate Python list of arrays, avoids the second transpose (transpose during assignment).

### Summary of Expected Speedup

| Fix | Effort | Estimated Gain | Risk |
|-----|--------|---------------|------|
| `chess.engine` bridge | Medium | 10–15% | Low (python-chess built-in) |
| Incremental UCI moves | Low | 3–5% | Low (standard UCI feature) |
| `savez` instead of `savez_compressed` | Trivial | 5–10% | Zero |
| Pre-allocate encode array | Trivial | 1–3% | Zero |
| Remove redundant checkpoint JSON | Trivial | <1% | Low |
| Remove redundant `os.makedirs` | Trivial | <1% | Zero |
| Pre-allocate shard arrays | Low | 1–2% | Low |
| **Total** | | **~20–35%** per-worker throughput improvement | |

**Important caveat:** These fixes improve overhead, not Stockfish search speed. The engine still spends 50-70% of time searching — that's the value you want. The goal is to eliminate the *wasted* 30-50% so each worker generates more games per unit of wall-clock time.

---

## [URGENT] Board Encoding Architecture: Why 8×8×73 (Not 64×64 From→To)

**Priority: HIGH (understanding for future architecture changes)** — The 73-direction encoding is a foundational design decision. Understanding why it was chosen (and when alternatives might apply) prevents architectural regressions.

### The Current Encoding (AlphaZero Convention)

The policy head outputs a `(B, 73, 8, 8)` spatial grid, flattened to `(B, 4672)` before softmax. Each of the 64 board squares predicts a 73-direction distribution. The action index is: `from_square_index * 73 + direction_idx`.

The 73 directions decompose chess movement into atomic primitives:

| Range | Count | Movement Primitive |
|-------|-------|--------------------|
| 0–6 | 7 | North: 1–7 squares (rook, queen, king lines, pawn pushes) |
| 7–13 | 7 | South: 1–7 squares |
| 14–20 | 7 | West: 1–7 squares |
| 21–27 | 7 | East: 1–7 squares |
| 28–34 | 7 | Northwest: 1–7 squares (bishops, queen, king diagonals) |
| 35–41 | 7 | Southeast: 1–7 squares |
| 42–48 | 7 | Northeast: 1–7 squares |
| 49–55 | 7 | Southwest: 1–7 squares |
| 56–63 | 8 | Knight moves: 8 unique L-shape (dx, dy) pairs |
| 64–66 | 3 | Pawn underpromotion (straight): Rook(0), Knight(1), Bishop(2) |
| 67–69 | 3 | Pawn underpromotion (capture left): same pieces |
| 70–72 | 3 | Pawn underpromotion (capture right): same pieces |
| **Total** | **73** | |

### Why This Beats 64×64 From-Square→To-Square

#### 1. Convolutional Weight Sharing
The policy head is a **convolutional** decoder:
```
Conv2d(256 → 32, 3×3) → Conv2d(32 → 73, 1×1) → (73, 8, 8) grid
```

The network learns 73 **directional feature detectors** that apply to every board square identically. A knight's L-shape at `e4` uses the exact same weights as a knight's L-shape at `h1`. A rook sliding 3 squares north uses the same "north" concept across all 8 ranks.

With a `64 × 64 = 4096` flat encoding, you lose spatial weight sharing. The network would need a fully-connected layer `(8×8×C) → 4096` with millions of independent weights, each learning `e2→e4` and `d2→d4` from scratch. Training data requirements would be ~50-100× higher.

#### 2. Chess Structure is Encoded, Not Learned
The 73 directions encode the fundamental movement primitives of chess. Knights always move in L-shapes. Sliding pieces always move along compass directions. Pawns have special promotion rules. The network doesn't discover these rules — they're baked into the encoding as an inductive bias. This is the same principle as CNNs using translation invariance for images: constraints on the model architecture reduce required training data.

#### 3. Underpromotions are Compact
With `64×64`, you'd need 5 copies of each square pair (no-promo + Queen/Rook/Knight/Bishop promotion) = `64 × 64 × 5 = 20,480` outputs. The 73-encoding handles this in 9 indices (64-72) because the promotion type is encoded within the direction index, not a separate dimension.

#### 4. Proven Architecture
AlphaZero (2018) used this exact encoding for chess, shogi, and Go. Leela Chess Zero (LC0) uses it. Every major neural chess engine uses it. The alternative `64×64` flat encoding has never been shown to match the sample efficiency of the direction-based approach.

### When Would 64×64 Be Better?

Only if you abandon convolutional architectures entirely — e.g., a pure transformer/MLP policy head with no spatial weight sharing. But then you lose the huge efficiency advantage of convolutions and need far more training data. For Antichess with its smaller public game corpus, convolutional weight sharing is even more critical than for standard chess.

### Current Input Encoding (16 Planes) vs AlphaZero Standard Chess (119 Planes)

Your input is significantly smaller than AlphaZero's 119-plane input for chess. This is correct for Antichess:

| Feature | AlphaZero Chess | BetaChess Antichess | Reason for difference |
|---------|----------------|---------------------|----------------------|
| Piece positions | 12 planes | 12 planes | Same |
| Move history | 8 × 2 = 16 planes | Not needed | Antichess has capture obligation — you can't repeat positions 3 times the same way |
| Repetition count | 2 planes | Not needed | Handled differently |
| 50-move clock | 1 plane | 1 plane (plane 14, normalized) | Same |
| Side to move | 1 plane | 1 plane (plane 12) | Same |
| Castling rights | 4 planes | 0 | No castling in Antichess |
| En passant | 1 plane | 1 plane (plane 15) | Same |
| Mandatory capture | N/A | 1 plane (plane 13) | Antichess-specific — critical for legal play |
| **Total** | **119** | **16** | |

The reduced input size is a feature, not a bug: Antichess has no castling, no move-history stacking requirement (since captures are mandatory, positions don't repeat in the same pattern), and the mandatory capture channel encodes the game's defining rule directly.

### Potential Future Input Enrichment

If the model plateaus and data diversity is not the bottleneck, consider these additional planes:

| Proposed Plane | Rationale | Priority |
|---------------|-----------|----------|
| Legal move count (normalized 0-1) | Differentiates positions with few vs many legal moves | Low |
| Pinned piece mask | Pieces that are pinned (can't move) — relevant for Antichess captures | Medium |
| Distance-to-promotion (per pawn) | Pawns racing to promote — critical in Antichess endgames | Medium |
| Material difference count | White pieces - Black pieces | Low |
| Ply count normalized to 0-1 | Position age — late-game vs early-game | Low |
| Is-king-in-check indicator | Redundant with legal move check but may help attention | Low |

Add only if profiling shows the model struggles with specific position types and data/architecture alone don't fix it.

---

## [URGENT] Finding Limiting Returns: The Min-Cut Methodology for Code

**Priority: HIGH — mental model for all future debugging and optimization.** This section establishes a systematic framework for tracing symptoms to root causes and identifying which optimization provides the largest return on effort. It replaces the "guess and check" approach with structured diagnosis.

### The Analogy: Code as a Flow Network

In the maxflow/min-cut problem from graph theory:
- **Nodes** = functions / modules / subsystems
- **Edges** = data flow / control flow between them
- **Capacity** = throughput / correctness at each edge
- **The min-cut** = the smallest set of edges whose removal disconnects source from sink = **the tightest bottleneck** = **the limiting return**

When performance plateaus (more data doesn't help, more training doesn't help, bigger model doesn't help), you have hit a min-cut. The constraint that, when removed, gives the **largest** improvement — that's the bottleneck. Everything else is a false lead.

### Technique 1: Backward-Slice Tracing (Find the Root Cause)

When a symptom appears far downstream (e.g., "MCTS priors are uniform", "loss is NaN", "model plays randomly"), do NOT guess at causes. Trace backward through the data flow from symptom to source:

```
Symptom: child_priors are all equal (MCTS.py:447)

Trace backward:
  ① priors[action_idxs] at line 447         ← Is priors flat before masking?
  ② child_priors from net(x) at line 434     ← Is network producing varied output?
  ③ net(x) returns policy.shape == (4672,)    ← Is model loaded? Weights non-random?
  ④ x = encode_board(board) at line 360      ← Is board tensor correct? All-zero?

The FIRST step where values violate expectations IS the root cause.
Everything downstream is just cascading symptoms.
```

**Practical rules:**
1. Instrument the data flow at every boundary with shape + min/max/mean + NaN checks.
2. Binary-search the call graph: test the midpoint first, not the start or end. Each check halves the search space.
3. Never change code before identifying the exact broken node. Fixing downstream symptoms without finding the source creates new bugs.

**Concrete example from this codebase (Bug B — Validation CUDA sync storm):**
- **Symptom:** Noticeable GPU pause between epochs.
- **Backward trace:** Pause happens at epoch boundary → validation loop → `.item()` calls → GPU pipeline flush each time.
- **Root cause:** 3,120 GPU synchronizations per validation pass from repeated `.item()`.
- **Fix:** Accumulate on GPU tensor, single `.item()` at end. 780× reduction in syncs.

### Technique 2: Isolate-and-Measure (Find the Min-Cut)

When a system plateaus, isolate each subsystem and measure its ceiling independently:

```
System Under Test: Training Pipeline

1. Isolate DATA: Generate a fixed dataset. Vary only model size.
   └─ Result: Accuracy stops improving at 16M params → MODEL is not the bottleneck (data is).

2. Isolate MODEL: Use a fixed model at current size. Vary only data volume.
   └─ Result: Accuracy keeps climbing with more data → DATA is the bottleneck.

3. Isolate COMPUTE: Use fixed data + fixed model. Double training time.
   └─ Result: Accuracy still decreasing, loss still dropping → COMPUTE is the bottleneck (not converged).

4. Isolate ARCHITECTURE: Use fixed data + fixed model size. Try 40 blocks vs 12.
   └─ Result: No improvement → ARCHITECTURE is not the bottleneck. Problem is elsewhere.
```

**The constraint that, when removed, gives the LARGEST improvement IS the min-cut.** This is where you invest engineering time.

### Your Codebase's Likely Min-Cuts (Hypothesis to Test)

| Suspected Bottleneck | Test | Expected Signal If True |
|---------------------|------|------------------------|
| **Data diversity** — Antichess has fewer public games | Double Stockfish games per iteration. Does training loss drop further? | Model overfits on existing data → needs more variety |
| **Model capacity** — 12 blocks, 256 channels (~16M params) vs LC0's 20-40 blocks | Temporarily try 20 blocks with same data. Does validation accuracy improve? | Policy accuracy significantly higher with more capacity |
| **Encoding richness** — 16 planes vs AlphaZero's 119 | Add move-count and piece-pin planes. Does the model play stronger endgames? | Model avoids blunders in specific position types |
| **Training convergence** — is loss still dropping at end of training? | Plot loss vs iteration (not just epoch). Is the curve flattening? | If loss still dropping → haven't converged, train longer. If flat → hit architecture/data ceiling. |
| **MCTS throughput** — search speed limits self-play data volume | Profile `UCT_search` per game. Is `deepcopy(board)` (Bug #6) the dominant cost? | If yes → reduce deep copy overhead. If network inference dominates → batch better. |
| **Stockfish data throughput** — game gen is the slowest pipeline step | Measure moves/sec per worker. Is subprocess I/O or Stockfish search dominating? | If I/O → apply chess.engine fix. If search → depth is the bottleneck (expected). |
| **Training hyperparameters** — LR schedule, batch size, weight decay | Sweep LR over {0.0005, 0.001, 0.002, 0.005}. Does best-LR produce better final loss? | Hyperparameter sensitivity → need LR finder / scheduler tuning |
| **Loss function balance** — policy_weight=1.5, value_weight=0.5, Q_weight=0.25 | Sweep value_weight over {0.1, 0.5, 1.0, 2.0}. Does value accuracy improve? | If value head is inaccurate → MCTS search quality suffers (bad evaluations steer search wrong) |

### Technique 3: The "One Thing" Rule

When optimizing, change exactly ONE variable at a time and measure. This seems obvious but is violated constantly:

- ❌ "I'll increase blocks to 20, increase channels to 320, double the batch size, and change to AdamW with cosine schedule."
- ✅ "I'll increase blocks to 20. Everything else unchanged. Measure. Then increase channels."

Without isolation, you cannot know which change caused the improvement (or regression). Each change is a data point. Multiple simultaneous changes are noise.

### Technique 4: Instrumentation Over Intuition

Before any optimization pass, insert cheap instrumentation:

```python
# In training loop:
t0 = time.perf_counter()
data = next(dataloader)        # time data loading
t1 = time.perf_counter()
out = model(data)               # time forward pass
t2 = time.perf_counter()
loss = criterion(out)           # time loss computation
t3 = time.perf_counter()
loss.backward()                 # time backward pass
t4 = time.perf_counter()
optimizer.step()                # time optimizer step
t5 = time.perf_counter()

# Log:
# data_load_ms, forward_ms, loss_ms, backward_ms, optim_ms
```

After 1 epoch, the distribution of these timings tells you exactly where time goes. Optimize the largest slice first. This is the same principle as the min-cut: the largest consumer of time IS the bottleneck.

### Priorities for This Codebase (Based on Analysis)

Based on the structural analysis of this codebase, the most likely limiting returns are:

1. **Codebase organization** (addressed in Section 1 above) — The current structure imposes a "development velocity tax" on every change. Fixing this unlocks faster iteration on everything else.

2. **Data throughput** — Self-play is bottlenecked by `deepcopy(board)` (Bug #6) and encoding overhead. Stockfish gamegen is bottlenecked by subprocess I/O. Both have measured fixes. More self-play data = better model = more accurate evaluations = all other metrics improve.

3. **Training convergence diagnostics** — There is currently no systematic tracking of whether the model has converged or is still improving. A simple "loss delta over last N epochs" metric would reveal whether more training would help.

4. **Value head accuracy** — The Q-value from the value head drives the entire MCTS search. If the value head is inaccurate, the tree search makes bad decisions regardless of policy quality. Monitoring value loss independently from policy loss (already done) and tracking value accuracy on a held-out set of positions with known outcomes would surface this.

5. **Opening book / curriculum balance** — Using too much human/Stockfish data can teach the model to imitate human play rather than discover optimal Antichess strategies. Using too little may not provide enough signal. The balance needs measurement.

---

## Project Goal

BetaChess is a Python/PyTorch AlphaZero-style Antichess engine. The practical goal is not to become LC0 quickly, but to turn this repo into a correct, measurable, scalable Antichess research engine.

Priorities:

1. Preserve Antichess rule correctness.
2. Fix search/training correctness issues before scaling.
3. Improve data quality and convergence without memorizing opening lines.
4. Keep Python/PyTorch for experimentation while moving only true hot paths lower-level if profiling proves it worthwhile.
5. Use LC0 as an engineering reference, not as a drop-in implementation or weight source.

## LC0 Reference Point

LC0 is a mature C++20 UCI chess engine with optimized MCTS/PUCT search, neural-network backends, batching, WDL value outputs, policy outputs, moves-left head, and a large training ecosystem.

Useful LC0 references:

- LC0 repository: https://github.com/LeelaChessZero/lc0
- LC0 overview: https://lczero.org/dev/overview/
- LC0 architecture: https://lczero.org/dev/lc0/architecture/
- LC0 AlphaZero/PUCT primer: https://lczero.org/dev/lc0/search/alphazero/
- LC0 backend interface notes: https://lczero.org/dev/old/interface/
- LC0 training server: https://training.lczero.org/

Important differences:

- LC0 plays standard chess. This repo targets Antichess.
- LC0 weights are not usable as Antichess truth.
- LC0 code is GPL-3.0, so direct adaptation has licensing consequences.
- LC0 strength comes from both engineering and enormous training scale. Architecture alone is not enough.

## Current Repo Architecture

Current important modules:

- `encoding.py`: Antichess board encoding and AlphaZero-style `8 * 8 * 73 = 4672` action encoding.
- `beta_chess.py`: PyTorch residual network with SE blocks, policy head, WDL value head, training loop, checkpoint loading/saving.
- `MCTS.py`: PUCT/FPU search, legal policy masking, root noise, batched inference, self-play dataset generation.
- `pipeline.py`: multi-process self-play plus training iteration orchestration.
- `arena.py`: model-vs-model evaluation and simple Elo-like stats.

Already implemented LC0-like ideas:

- Side-to-move-aware input.
- Legal move masking and policy renormalization.
- WDL value head with `Q = W - L`.
- PUCT search with FPU.
- Root Dirichlet noise during self-play.
- Batched neural inference.
- Side-to-move value targets.
- Compact per-legal-move edge arrays in MCTS nodes.

## Expected Outputs

Neural network outputs:

- Policy: shape `(batch, 4672)`, probability distribution over encoded moves.
- Value: shape `(batch, 3)`, WDL probabilities.
- Search scalar: `Q = W - L`.

MCTS output:

- Encoded move id in `[0, 4671]`.
- Search policy target generated from root visit counts.
- Move decoded via `encoding.decode_action()`.

Running `python pipeline.py` should create:

- `datasets/iterN/dataset_cpu...` self-play shards.
- `model_data/current_net_trained8_iterN.pth.tar` checkpoints.
- `loss_vs_epoch_iterN.png` loss plots.
- `training_checkpoint.json` progress state.

Expected strength:

- Initial checkpoint is effectively random.
- Current default scale is for local iteration, not competitive play.
- Strong play requires much larger and cleaner self-play, evaluation gating, and better throughput.

## Known Limitations And Likely Bugs

Fix these before major scaling:

1. Root Dirichlet noise is applied whenever the root expands, including arena/evaluation search. Evaluation should disable noise. **(FIXED: separate search_mode parameter, "eval" disables noise)**
2. `train()` saves the best validation checkpoint, but `pipeline.py` later saves the final epoch weights over the same target path. Preserve the best model instead. **(FIXED: separate paths for best vs final)**
3. Current iteration data is passed into `train()`, then `load_some_previous_games(iteration)` can reload the same iteration, duplicating samples. **(FIXED: deduplication and iteration filtering)**
4. `range(start_iteration, NUM_ITERATIONS + 1)` runs one more iteration than the setting name implies. **(FIXED: clarified semantics)**
5. Batched MCTS can evaluate the same unexpanded leaf multiple times in one batch. Add pending-leaf handling or real virtual loss. **(FIXED: leaf deduplication in batch)**
6. MCTS uses frequent `copy.deepcopy(board)`, which is likely a major bottleneck.
7. `arena.py` does not discover newly added model files after `model_stats.txt` exists. **(FIXED: always discovers new files)**
8. Requirements are unpinned, so environments are not reproducible.
9. Training has no source-aware sample weighting or source quotas. **(FIXED: per-source weights + quotas)**
10. There is no proper promotion gate that accepts a new checkpoint only if it beats the old one. **(FIXED: evaluation.py promotion_gate)**

### Newly Identified & Fixed Bugs (Iteration 4)

#### Bug A: Early Stopping Counter Burns on Non-Validation Epochs (FIXED)
**Location:** `beta_chess.py:1401`

**Symptom:** Training stopped earlier than it should have. Despite loss continuing to drop, the early stopping counter reached `PATIENCE` because it incremented on epochs where validation didn't even run.

**Root cause:** The early stopping `counter` was incremented every epoch, including the 3 out of 4 epochs where no validation was performed. With `PATIENCE=64` and validation every 4th epoch, only ~16 actual validation checks occurred before early stopping fired. The other ~48 ticks were wasted on non-validation epochs.

**Compounding factor:** EMA smoothing (`alpha=0.9`) makes the tracked metric lag significantly behind real validation loss improvements. A genuine 0.1 drop in raw val loss only moves the EMA by 0.01 per validation run. With ~16 validation checks total, EMA often couldn't catch up to real improvements before patience expired.

**Fix:** Removed the `else` block at line 1401 that unconditionally incremented `counter` on non-validation epochs. Counter now only increments when validation actually runs and the EMA-smoothed value fails to beat `best_val_loss`.

**Impact on existing checkpoints:** Zero. All iter0-3 checkpoints are valid (they represent the best validation snapshots those runs produced). The crash-resume checkpoint (`crash_resume_iter4.pth.tar`, 32MB) includes full optimizer/scheduler state for seamless resumption.

#### Bug B: Validation Loop CUDA Synchronization Storm (FIXED)
**Location:** `beta_chess.py:1316-1351`

**Symptom:** Noticeable pause between epochs on CUDA devices, especially every 4th epoch. GPU appeared to "think about the device" during validation passes.

**Root cause:** The validation loop called `.item()` on CUDA tensors 4 times per batch (one per loss component), each triggering a full GPU→CPU pipeline flush. With ~780 batches per validation epoch, this caused **~3,120 unnecessary GPU synchronizations** per validation pass. Each sync tears down the GPU execution pipeline and serializes what should be parallel work.

**Fix:** Changed validation loss accumulators from Python floats to GPU-side tensors (`torch.tensor(0.0, device=DEVICE)`). Losses are summed on-GPU across all batches, with a single `.item()` per component at the loop end. **~3,120 syncs → 4 syncs per validation epoch** — a ~780× reduction in synchronization overhead.

**Impact on existing checkpoints:** Zero. Loss values are numerically identical — only the accumulation mechanism changed. All checkpoints and crash-resume state remain fully compatible.

## Caching & Interprocess Performance Plan

The current architecture creates fresh caches per search, per worker, and per iteration — discarding evaluations that could compound value across operations. This is analogous to running SGD without momentum: every update starts from scratch instead of building on prior work.

### Current Cache Waste

| Component | RAM per worker | Created | Discarded | Waste |
|-----------|----------------|---------|-----------|-------|
| TranspositionTable (1M entries) | ~289MB | Every `UCT_search()` call | After each move | Evaluations from positions seen 5 moves ago are lost |
| EvalCache (65K entries) | ~7MB | Every `UCT_search()` call | After each move | Same board evaluated by workers 2-4 though worker 1 already saw it |
| `encode_board()` | 0 (recomputed) | Every call | Immediately | Same FEN encoded dozens of times within one search |
| `legal_action_indices()` | 0 (recomputed) | Every call | Immediately | `board.legal_moves` is one of the most expensive Python-chess calls |

**Total RAM with 4 MCTS workers:** 4 × (289MB + 7MB) = **~1.2GB** for isolated, non-reusable caches.

### Tier 1: Zero-RAM, Instant Wins

These change zero memory footprint and modify existing logic only.

**1a. Fix TT depth tracking** (`transposition.py:100`, `MCTS.py:562`)
- **What:** Every TT entry is currently stored with `depth=0`, making the depth-preferred eviction policy useless (all entries appear equal, eviction is arbitrary).
- **Fix:** Store actual `node.depth` (distance from search root). Deeper evaluations are more expensive to recompute and should be retained preferentially.
- **RAM:** 0 | **Risk:** Zero (one integer change) | **Gain:** TT holds onto actually-valuable entries instead of arbitrary ones.

**1b. Persistent DataLoader workers** (`beta_chess.py:1205,1210,1214,1217`)
- **What:** DataLoader workers are respawned every epoch — unnecessary process creation overhead.
- **Fix:** Add `persistent_workers=True` to all `DataLoader()` calls so workers survive across epochs.
- **RAM:** ~150MB temporary (worker state, reclaimed at training end) | **Risk:** Zero | **Gain:** No respawn overhead per epoch, ~5-10% faster epoch transitions.

**1c. Pre-transpose state tensors at save time** (`beta_chess.py` save_as_npz and BoardData)
- **What:** State tensors are stored as `(8,8,16)` in NPZ files and transposed to `(16,8,8)` on every `BoardData.__getitem__()` call. With 150K positions × 256 epochs, this is millions of redundant transposes.
- **Fix:** Store tensors as `(16,8,8)` at save time, remove the transpose from `__getitem__()`. Same bytes, different layout.
- **RAM:** 0 | **Risk:** Zero (identical data, different stride) | **Gain:** Eliminates millions of transposes per training run.

### Tier 2: Small RAM (~80MB/worker), High Hit Rate

**2a. Cross-move TT persistence** (`MCTS.py`)
- **What:** The TT is discarded after every `UCT_search()`. The next move's search starts fresh, rebuilding the TT from scratch. Positions at the root of move N+1 share many sub-positions with move N.
- **Fix:** Pass the previous move's TT forward (the `subtree_reuse` mechanism at 25% probability already has the plumbing for passing search state). Prune entries below the new root depth to prevent unbounded growth.
- **RAM:** 0 net new (reuses existing allocation; pruning caps growth) | **Risk:** Low (plumbing exists) | **Gain:** 15-30% fewer NN inferences per game. The TT naturally accumulates knowledge from earlier positions — a "momentum" of search knowledge.

**2b. Encoding cache** (new in `encoding.py`)
- **What:** `encode_board()` is called from scratch for every leaf that reaches inference. `legal_action_indices()` is called from scratch for every expanded node. Both recompute the same results for repeated FENs within a search.
- **Fix:** A single LRU cache mapping `FEN → (encoded_tensor, action_indices)` that combines both expensive operations in one lookup. Capacity: 16K entries × ~4.2KB = ~66MB per worker.
- **RAM:** ~66MB per worker | **Risk:** Low (pure memoization — same input → same output, no side effects) | **Gain:** 10-20% faster leaf preparation and node expansion. MCTS with 256 reads visits many repeated FENs via transpositions.

### Tier 3: Interprocess Sharing (~900MB net savings)

**3a. Shared TranspositionTable across MCTS workers** (`pipeline.py` + `MCTS.py`)
- **What:** 4 MCTS workers each maintain their own isolated TT (1M entries × 289MB each = 1.2GB total). If worker 1 evaluates position X, workers 2-4 don't benefit — they perform duplicate network inferences.
- **Fix:** Single TT in `multiprocessing.shared_memory.SharedMemory` shared by all workers. Write once (with `multiprocessing.Lock`), read lock-free (entries are immutable after write). Worker 1 evaluates X → workers 2-4 get cache hits.
- **RAM:** **-900MB net savings** (1×289MB shared vs 4×289MB isolated) | **Complexity:** High — `SharedMemory` with proper synchronization is non-trivial.
- **Alternative simpler approach:** A dedicated inference server process (LC0/AlphaZero pattern). Workers send FENs to it → it batches them → runs inference → caches results → distributes them back. This is architecturally cleaner but requires refactoring the worker model.

### What NOT to Cache (RAM Overuse Risks)

- **Cross-iteration TT**: Grows unboundedly — 40 iterations × 1M entries would consume >10GB even with deduplication.
- **Full-board encoding per dataset entry**: 150K positions × 4KB = 600MB — not worth it when DataLoader already handles prefetching.
- **Per-epoch precomputed targets**: Duplicates dataset size in memory.
- **Global FEN→bitboard table**: Scales with game length × number of games — unbounded.

### Expected Cumulative Speedup

| Tier | Change | Estimated Impact |
|------|--------|-----------------|
| 1a | TT depth fix | Better cache hit rate (deep entries survive eviction) |
| 1b | Persistent workers | ~5-10% faster training epoch transitions |
| 1c | Pre-transpose state | ~3-5% faster per-sample data loading |
| 2a | Cross-move TT | 15-30% fewer NN inferences per game |
| 2b | Encoding cache | 10-20% faster MCTS leaf preparation |
| 3a | Shared TT | 25-40% fewer total NN inferences across all workers |

### Implementation Priority

1. **Tier 1** — All three are one-line changes with zero risk. Apply together.
2. **Tier 2** — Cross-move TT first (highest impact), then encoding cache.
3. **Tier 3** — Highest complexity but highest reward. Only after Tiers 1-2 are validated.

---

## Opening Books And Solved Data

Antichess is weakly solved as a White win beginning with `1.e3`, so opening data can help but can also trap the model into memorizing narrow lines.

Use opening and solved data as curriculum, not permanent truth.

Recommended policy:

- Do not force book moves forever.
- Do not always start with `1.e3`.
- Use book starts only for the first few plies and only with probability.
- Decay book usage over training.
- Cap book samples to a small fraction of each training batch.
- Use solved WDL labels only when the source is genuinely solved.
- Treat unsolved book recommendations as low-weight policy hints.

Suggested schedule:

- Iterations 0-3: 30-50% book-start games.
- Iterations 4-10: 10-20% book-start games.
- Later: 0-5% book-start games for regularization only.

Suggested sample weights:

- Solved value labels: `1.0`.
- Book policy-only labels: `0.1-0.3`.
- Self-play labels: `1.0`.

Implementation idea:

- Add an optional `book_starts` loader.
- At self-play game start, sample a short line with configured probability.
- Push the sampled legal prefix onto the board.
- Continue normal MCTS/self-play from that position.
- Save generated positions normally as self-play, not as permanent book truth.

## Lichess Antichess Data Strategy

Lichess provides public Antichess PGN files in the open database:

- https://database.lichess.org/

Use Lichess games for supervised warm-starting and policy regularization, not as final truth. Human games are noisy and include mistakes.

Recommended filtering:

- Require `[Variant "Antichess"]`.
- Prefer both players above a rating threshold, e.g. `2000+` or `2200+`.
- Exclude ultra-fast games where possible.
- Exclude abnormal terminations where possible.
- Skip very short games unless they are known theoretical lines.
- Optionally deduplicate positions by FEN.

Training usage:

- First use Lichess as policy pretraining.
- Use final game result labels with very low weight or disable them initially.
- After warm start, self-play should dominate.

Suggested sample weights:

- Lichess policy: `0.05-0.25`.
- Lichess value: `0.02-0.1`, or `0.0` until validated.
- Self-play policy/value: `1.0`.

Suggested source mix:

- Early warm start: up to 50-80% human policy samples for a short pretraining phase.
- Main training: 70-90% self-play, 5-20% Lichess, 0-10% book/solved data.
- Evaluation/promotion: never use Lichess or book moves directly.

Avoid slowing training:

- Do not parse raw PGN during every training iteration.
- Preprocess once into compact shards.
- Store move index instead of full one-hot policy when possible.
- Expand one-hot or soft policy inside the dataset loader only when needed.

Suggested preprocessed data layout:

```text
datasets/
  human_antichess/
    shard_000.npz
    shard_001.npz
  book/
    shard_000.npz
  iter0/
  iter1/
```

Suggested row format:

```python
[state, policy_or_move, value, source, weight]
```

For backward compatibility, loaders should still accept:

```python
[state, policy, value]
```

## Training Loss And Dataset Changes

Add weighted samples to the training stack.

Target behavior:

- `BoardData.__getitem__()` returns `state, policy, value, weight, source`.
- `ChessLoss` computes per-sample policy and value losses.
- Multiply each sample loss by its configured weight.
- Optionally support separate `policy_weight` and `value_weight`.

Better row format:

```python
{
    "state": state,
    "policy": policy,
    "value": value,
    "source": "selfplay",
    "policy_weight": 1.0,
    "value_weight": 1.0,
}
```

Conservative first step:

- Support old list rows and new dict rows.
- Convert both into a normalized internal row structure.
- Do not break existing datasets.

## Evaluation And Promotion

Add a clean evaluation path before trusting training improvements.

Evaluation requirements:

- No Dirichlet noise.
- Deterministic or low-temperature move choice.
- Fixed number of reads.
- Alternating colors.
- Same opening starts for both models when book starts are used.
- Save PGNs or compact game logs for debugging.

Promotion gate:

- Train candidate `iterN+1`.
- Run candidate vs current best.
- Promote only if candidate passes a configured threshold, for example 55% score over enough games.
- Otherwise keep current best and continue generating data from the best available model.

## Lower-Level Rewrite Plan

A full rewrite is possible, but should not be the first move. Python has little compile cost; C++ or Rust will compile slower but can run search much faster.

Keep in Python:

- Model definition experiments.
- Training loop.
- Dataset mixing.
- Analysis scripts.

Move lower-level only after profiling:

- Antichess board representation.
- Legal move generation.
- MCTS tree storage and traversal.
- Board copy/make/unmake operations.
- Inference batching queue.
- Self-play workers.

Possible paths:

1. Optimize Python first:
   - Disable evaluation noise.
   - Fix duplicate data.
   - Add profiling.
   - Reduce `deepcopy`.
   - Use better batching.
   - Try `torch.compile` for inference/training where supported.

2. Hybrid approach:
   - Python training.
   - C++/Rust extension for movegen and MCTS.
   - ONNX Runtime, libtorch, TensorRT, DirectML, CUDA, or CPU DNNL for inference.

3. LC0 fork:
   - Highest long-term ceiling.
   - Highest complexity.
   - Requires Antichess rules, policy mapping, input encoding, terminal scoring, self-play integration, and fresh training.
   - GPL-3.0 obligations apply.

Recommended near-term choice:

- Do not rewrite the entire repo yet.
- First fix correctness and add benchmarks.
- Then optimize the measured bottlenecks.

## Implementation Roadmap

### Phase 1: Correctness And Reproducibility

- Completed: add pinned or bounded dependency versions.
- Completed: add basic tests for move encode/decode across random Antichess positions.
- Completed: add terminal-value tests for Antichess wins/losses/draws.
- Completed: add separate MCTS modes: `selfplay`, `eval`, `analysis`.
- Completed: disable root noise outside self-play.
- Completed: fix checkpoint best/final overwrite behavior.
- Completed: fix duplicated current-iteration training data.
- Completed: clarify `num_iterations` semantics.
- Completed: make `arena.py` discover new checkpoints even when stats file exists.

### Phase 2: Measurement

- Completed: add a benchmark script:
  - model inference positions/sec.
  - MCTS reads/sec.
- Pending: self-play moves/sec.
- Pending: average inference batch size.
- Pending: time spent in encoding, board copying, network inference, selection, expansion.
- Completed: log training source mix and sample counts.
- Completed: log policy loss and value loss separately.
- Completed: log validation source counts.

### Phase 3: Data Mixing

- Completed: add weighted dataset rows.
- Completed: add source-aware loss weighting.
- Completed: add dataset-level source quotas before train/validation splitting.
- Pending: add per-batch source quotas if dataset-level caps are not enough.
- Completed: add compatibility for old datasets.
- Completed: add preprocessed shard loading for human/book data.

### Phase 4: Lichess Import

- Completed: create `human_import.py`.
- Completed: stream `.pgn`, `.pgn.gz`, or `.pgn.zst` files.
- Completed: filter Antichess games by rating/time/result/rated status/termination.
- Completed: convert positions to compact `.npz` shards.
- Completed: store source and weights.
- Completed: add importer and shard loading tests.

### Phase 5: Opening And Solved Data

- Add book-start support for self-play.
- Add book/solved data loader.
- Add decaying book-start probability.
- Add config controls for max book plies and source weights.
- Ensure evaluation disables forced book moves unless specifically testing openings.

### Phase 6: Evaluation Gate

- Completed: add deterministic model-vs-model evaluation.
- Completed: save promotion decisions to `promotion_history.jsonl`.
- Completed: add promotion threshold.
- Completed: make pipeline train candidate and promote/reject when enabled.
- Pending: save full PGNs or compact move logs for each evaluation game.

### Phase 7: Performance

- Completed: profile before rewriting.
- Pending: reduce board-copy overhead if profiling shows it matters.
- Completed: add pending-leaf deduplication for batched MCTS.
- Completed: cache immutable node terminal values.
- **URGENT:** Apply Stockfish gamegen bottlenecks fixes (see [URGENT] Stockfish section):
  - Replace raw subprocess with `chess.engine.SimpleEngine`.
  - Use incremental UCI position updates (eliminate `board.fen()` per move).
  - Switch `savez_compressed` → `savez` (no zlib overhead).
  - Pre-allocate `encode_board` arrays and shard output arrays.
  - Remove redundant checkpoint JSON and `os.makedirs`.
- **URGENT:** Apply codebase restructuring (see [URGENT] Architecture Overhaul section):
  - Create `utils.py`, `beta_chess/config.py`.
  - Split `beta_chess.py` into `beta_chess/` package (model, loss, data_loader, curriculum, trainer, checkpoint, diagnostics).
  - Split `MCTS.py` into `search/mcts.py` and `search/self_play.py`.
  - Slim `pipeline.py` to dispatch-only.
  - Create `data_generation/` and `evaluation/` packages.
  - Add `__init__.py` everywhere.
- Pending: improve inference batching/backend utilization.
- Consider ONNX export for inference.
- Consider C++/Rust extension only for measured hot paths.

## Configuration Additions To Consider

```json
{
  "mcts": {
    "mode": "selfplay",
    "add_root_noise": true,
    "eval_temperature": 0.0,
    "virtual_loss": 1.0
  },
  "data": {
    "selfplay_weight": 1.0,
    "lichess_policy_weight": 0.15,
    "lichess_value_weight": 0.0,
    "book_policy_weight": 0.2,
    "book_value_weight": 1.0,
    "max_human_fraction": 0.2,
    "max_book_fraction": 0.1
  },
  "book": {
    "enabled": false,
    "start_probability": 0.25,
    "max_plies": 8,
    "decay_per_iteration": 0.9
  },
  "evaluation": {
    "enabled": true,
    "num_games": 40,
    "num_reads": 256,
    "promotion_score": 0.55
  }
}
```

## Immediate Next Edits (Reordered Per URGENT Analysis Above)

The next practical coding pass should follow the priority established in the URGENT sections above, NOT the original ordering:

### Priority A: Codebase Restructuring (unblocks everything else)
1. Create `utils.py` — centralize `white_result_value()`, hardcoded paths, shared helpers.
2. Create `beta_chess/config.py` — single `load_config()` replacing 5 duplicate `load_settings()`.
3. Split `beta_chess.py` (2084 lines) into `beta_chess/` package: `model.py`, `loss.py`, `data_loader.py`, `curriculum.py`, `trainer.py`, `checkpoint.py`, `diagnostics.py`.
4. Split `MCTS.py` into `search/mcts.py` and `search/self_play.py`.
5. Slim `pipeline.py` to dispatch-only (~300 lines).
6. Create `data_generation/` and `evaluation/` packages.
7. Add `__init__.py` everywhere — fix test imports.

### Priority B: Stockfish Game Generation Performance (direct throughput gain)
8. Replace raw subprocess with `chess.engine.SimpleEngine` (eliminates busy-polling).
9. Use incremental UCI move updates (eliminates `board.fen()` per move).
10. Switch from `np.savez_compressed` to `np.savez` (no zlib overhead on small arrays).
11. Pre-allocate `encode_board` array (eliminates per-move allocation).
12. Remove redundant checkpoint JSON and `os.makedirs` calls.

### Priority C: Diagnostics & Measurement (inform future decisions)
13. Add per-step timing instrumentation to training loop (data load / forward / backward / optimizer ms).
14. Plot loss-vs-iteration curves to determine if model is converging or plateauing.
15. Track value head accuracy on held-out known-outcome positions.
16. Measure MCTS `deepcopy(board)` overhead — if confirmed dominant, fix Bug #6.

### Priority D: Feature Completeness (original next-edits)
17. Add optional book-start support with decay.
18. Save full PGNs or compact move logs for promotion-gate games.
19. Investigate inference/backend speed if profiling shows it dominates.
20. Add per-batch source quotas if dataset-level caps are insufficient.

**Guiding principle:** Do not start with a full lower-level rewrite. The repo needs structural hygiene, measurement, and targeted bottleneck fixes first.
