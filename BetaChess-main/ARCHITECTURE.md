# BetaChess Architecture

Design decisions, data flow, and the reasoning behind key choices. This document explains _why_ things are built the way they are. For _what to do next_, see [DEVELOPMENT_PLAN.md](DEVELOPMENT_PLAN.md).

---

## System Overview

BetaChess follows the classic AlphaZero reinforcement learning loop:

```
┌──────────────┐    data    ┌──────────────┐   weights   ┌──────────────┐
│  Self-Play   │──────────▶│   Training   │───────────▶│  Evaluation  │
│   (MCTS)     │           │    (NN)      │            │   (Gate)     │
└──────┬───────┘           └──────────────┘            └──────┬───────┘
       │                                                       │
       │  ┌──────────────────────────┐                         │
       └──│ Expert Data (Stockfish,  │◀────────────────────────┘
          │ Lichess, solved endgames)│   promote/reject
          └──────────────────────────┘
```

### Data Flow Per Iteration

1. **Generate** — Stockfish expert games (decaying count) + Lichess position window
2. **Self-play** — MCTS workers play games against themselves using current best model
3. **Consolidate** — All sources merged into NPZ shards with per-source weights
4. **Train** — Neural network trained on weighted multi-source dataset
5. **Evaluate** — Candidate plays N games vs baseline with deterministic search
6. **Promote/Reject** — Gate decides: candidate >55% win-rate → new baseline, else discarded

---

## Board Encoding: 16-Plane Input

The neural network sees the board as an `(8, 8, 16)` tensor. This is deliberately smaller than AlphaZero's 119-plane chess input — correct for Antichess.

### Plane Layout

| Planes | Content | Antichess Rationale |
|--------|---------|---------------------|
| 0–5 | White pieces (P, N, B, R, Q, K) | Standard |
| 6–11 | Black pieces (P, N, B, R, Q, K) | Standard |
| 12 | Side to move (all-ones if White, all-zeros if Black) | Standard |
| 13 | Mandatory capture flag (has legal captures?) | **Antichess-specific** — captures are mandatory, shapes the entire game |
| 14 | 50-move clock (normalized 0–1) | Standard |
| 15 | En passant target square | Standard |

### Why Not 119 Planes Like AlphaZero?

| AlphaZero Plane | Needed in Antichess? | Reason |
|-----------------|---------------------|--------|
| Castling rights (4 planes) | No | No castling in Antichess |
| Move history (16 planes) | No | Mandatory captures prevent 3-fold repetition patterns |
| Repetition count (2 planes) | No | Handled differently |
| Everything else | Yes | Standard chess planes |

The reduced input is a feature — fewer planes = less compute per inference, and Antichess's mandatory-capture rule is encoded directly (plane 13).

### Potential Future Planes

If the model plateaus on endgame understanding, consider adding (see `DEVELOPMENT_PLAN.md` for prioritization):

| Plane | Priority |
|-------|----------|
| Pinned piece mask | Medium |
| Distance-to-promotion per pawn | Medium |
| Legal move count (normalized) | Low |
| Material difference | Low |

---

## Action Encoding: 8×8×73 = 4672-Dimensional Policy

The policy head outputs a `(73, 8, 8)` spatial grid, flattened to 4672 indices. Each of the 64 squares predicts a 73-direction distribution. Action index: `from_square × 73 + direction`.

### Direction Decomposition

| Range | Count | Movement |
|-------|-------|----------|
| 0–6 | 7 | North (1–7 squares — rook, queen, king, pawn pushes) |
| 7–13 | 7 | South |
| 14–20 | 7 | West |
| 21–27 | 7 | East |
| 28–34 | 7 | Northwest |
| 35–41 | 7 | Southeast |
| 42–48 | 7 | Northeast |
| 49–55 | 7 | Southwest |
| 56–63 | 8 | Knight moves (8 L-shape pairs) |
| 64–66 | 3 | Pawn underpromotion (straight): R, N, B |
| 67–69 | 3 | Pawn underpromotion (capture left): R, N, B |
| 70–72 | 3 | Pawn underpromotion (capture right): R, N, B |

### Why This Beats 64×64 From→To Square Encoding

1. **Convolutional weight sharing** — The policy decoder learns 73 directional feature detectors applied identically at every square. A knight L-shape at `e4` shares weights with a knight L-shape at `h1`. A flat `64×64 = 4096` encoding would require independent weights per square pair (~50-100× more training data).

2. **Inductive bias** — Chess movement primitives (straight lines, diagonals, L-shapes, promotions) are baked into the encoding. The network doesn't discover these from scratch.

3. **Compact underpromotions** — 9 direction indices handle all promotion types. A 64×64 encoding would need 5 copies per square pair (no-promo + Q/R/N/B) = 20,480 outputs.

4. **Proven** — AlphaZero, LC0, and every major neural chess engine uses this scheme.

### When Would 64×64 Be Better?

Only with a pure transformer/MLP policy head (abandoning convolution). This would need far more training data — prohibitive for Antichess given the smaller public game corpus.

---

## Model Architecture

### ChessNet (Default: 12 blocks, 256 channels, ~16M params)

```
Input (16, 8, 8)
    │
    ▼
ConvBlock: Conv2d(16→256, 3×3) + BatchNorm + ReLU
    │
    ▼
ResBlock ×12 ─── identity skip connection
    │  ├─ Conv2d(256→256, 3×3) + BatchNorm + ReLU
    │  ├─ SqueezeExcitation(256→64)
    │  └─ Dropout(0.1)
    │
    ├──────────────────┬──────────────────────┐
    ▼                  ▼                      ▼
Policy Head       Value Head (WDL)      Moves-Left Head
    │                  │                      │
Conv2d→32,1×1     Conv2d→32,1×1         Conv2d→16,1×1
    │                  │                      │
Flatten→4672       AdaptiveAvgPool→1       AdaptiveAvgPool→1
    │                  │                      │
Softmax            FC 256→80                FC 256→80
                   │                        │
                   FC 80→3                  FC 80→1→Sigmoid
                   │
                   Softmax
```

### Heads

- **Policy**: 4672-way softmax — probability distribution over encoded moves
- **Value**: 3-way softmax (Win / Draw / Loss) — LC0 convention
- **Q-value**: Derived from WDL as `Q = Win − Loss` — used by MCTS
- **Moves-left**: Sigmoid scalar — how many plies remain (auxiliary training signal)

### Scaling

| Parameter | Small | Medium (default) | Large |
|-----------|-------|------------------|-------|
| ResBlocks | 8 | 12 | 20 |
| Conv channels | 128 | 256 | 320 |
| SE bottleneck | 16 | 64 | 64 |
| Parameters | ~2.5M | ~16M | ~40M |

---

## Training

### Loss Function

Total loss is a weighted sum across all three heads:

```
Loss = 1.5 × PolicyCrossEntropy
     + 0.5 × ValueCrossEntropy(WDL)
     + 0.25 × Q_to_Z_MSE          (search value vs game outcome)
     + 0.2 × MovesLeftSmoothL1
```

The **3:1 policy:value ratio** (1.5:0.5) reflects that good moves generalize across data sources, while position evaluations are source-dependent and should be learned with less precision.

### Multi-Source Data Mixing

Each training sample carries `(state, policy, value, source, weights)`:

| Source | Policy Weight | Value Weight | Notes |
|--------|:------------:|:------------:|-------|
| Self-play | 1.0 | Ramps 0.30→1.0 | Value weight increases with iteration |
| Stockfish | 1.0 | 1.0 | Expert data, trusted |
| Lichess | 0.5 | 0.5 | Human games, noisy labels |
| Solved endgames | 1.0 | 1.0 | Ground truth |
| Opening book | 0.0 | 0.8 | Value only — policy already chosen by Stockfish |

### Curriculum Phases

Four phases shift the data mix as model improves:

| Phase | Iterations | Dominant Source | Mix |
|-------|-----------|-----------------|-----|
| 1 | 0–3 | Stockfish (50%) + Lichess (35%) | Expert heavy |
| 2 | 4–8 | Stockfish (40%) + Self-play (30%) | Transition |
| 3 | 9–20 | Self-play (60%) + SF/LC (20%/20%) | Self-play dominant |
| 4 | 21+ | Self-play (85%) + SF floor (3%) | Self-sustaining |

Stockfish and Lichess never go to zero — small floors act as regularization signals.

---

## MCTS Search

### PUCT Selection

Child nodes are selected by maximizing:

```
U(s, a) = Q(s, a) + c_puct × P(s, a) ×  √N_parent / (1 + N_child)
```

where `Q` is the mean value from backups, `P` is the neural network prior, and `N` are visit counts.

### Key Optimizations

| Technique | Effect |
|-----------|--------|
| Batched inference | 64 leaves per NN forward pass |
| Virtual loss | Prevents multiple search threads from choosing the same child |
| Leaf deduplication | Same leaf appearing twice in a batch gets one inference |
| Transposition table | 1M-entry LRU cache with depth-preferred eviction |
| Subtree reuse (25%) | Carries forward child subtrees between moves |

### Self-Play vs Evaluation

| Parameter | Self-Play | Evaluation |
|-----------|----------|------------|
| Dirichlet noise | 0.3 × 0.95^iteration | Disabled |
| Temperature | 1.0 (first 12 moves) | 0.0 (argmax) |
| Virtual loss | 1.0 | N/A |

---

## Finding Limiting Returns: The Min-Cut Methodology

When performance plateaus (more data doesn't help, more training doesn't help), use this framework to find the true bottleneck.

### The Analogy

Code is a flow network. Nodes are functions/modules. Edges are data flow. The **min-cut** is the tightest constraint — the bottleneck that, when removed, gives the largest improvement.

### Technique 1: Backward-Slice Tracing

When a symptom appears, trace backward through data flow:

```
Symptom: child priors are all equal
  ① Check priors before masking      — still flat?
  ② Check net(x) output              — policy varied?
  ③ Check net loaded with weights    — not random init?
  ④ Check x = encode_board(board)    — tensor correct?
```

The **first** step where values violate expectations IS the root cause. Everything downstream is cascading symptoms.

### Technique 2: Isolate-and-Measure

Test each subsystem independently:

```
1. Fixed dataset, vary model size   → If accuracy stops improving → data is bottleneck
2. Fixed model, vary data volume    → If accuracy keeps climbing → data is bottleneck
3. Fixed both, double training time → If loss still dropping → compute is bottleneck
4. Fixed both, try 40 vs 12 blocks  → If no improvement → architecture is not bottleneck
```

### Technique 3: The "One Thing" Rule

Change exactly ONE variable at a time. "Increase blocks to 20, double channels, change optimizer" = three data points destroyed. Each change is a hypothesis test.

### Technique 4: Instrumentation Over Intuition

Before any optimization pass:
```python
t0 = time.perf_counter(); data = next(dataloader)    # data load ms
t1 = time.perf_counter(); out = model(data)           # forward ms
t2 = time.perf_counter(); loss.backward()             # backward ms
t3 = time.perf_counter(); optimizer.step()            # optim ms
```

After 1 epoch, the distribution tells you exactly where time goes. Optimize the largest slice.

---

## Caching Strategy

### Current State (Waste)

| Component | RAM per Worker | Lifetime | Waste |
|-----------|---------------|----------|-------|
| TranspositionTable (1M) | ~289MB | Per search call | Discarded between moves |
| EvalCache (65K) | ~7MB | Per search call | Not shared across workers |
| `encode_board()` | 0 (CPU) | Per call | Same FEN encoded dozens of times |

**Total with 4 workers:** ~1.2GB for isolated caches.

### Tiered Plan

**Tier 1 — Zero RAM, Instant** (apply together):
- Fix TT depth tracking (always stored as 0 — eviction is arbitrary)
- `persistent_workers=True` on DataLoaders
- Pre-transpose state tensors at save time (`(8,8,16)` → `(16,8,8)`)

**Tier 2 — Small RAM, High Hit Rate**:
- Cross-move TT persistence (pass TT forward between moves)
- Encoding cache (FEN → encoded_tensor + action_indices, ~66MB/worker)

**Tier 3 — Interprocess Sharing** (~900MB net savings):
- Shared TT across workers via multiprocessing shared memory

Full details and expected speedups in [DEVELOPMENT_PLAN.md](DEVELOPMENT_PLAN.md).

---

## LC0 Comparison

LC0 is a mature C++20 UCI engine for standard chess. This project uses it as an engineering reference, not as code to port.

### What We Share with LC0

- AlphaZero-style 8×8×73 action encoding
- PUCT search with FPU
- WDL value head with Q = W − L
- Batched neural inference
- Dirichlet noise during self-play
- Transposition table

### Key Differences

| Aspect | LC0 | BetaChess |
|--------|-----|-----------|
| Game | Standard chess | Antichess (giveaway) |
| Language | C++20 | Python (PyTorch) |
| License | GPL-3.0 | MIT |
| Training | Distributed (training.lczero.org) | Single-machine pipeline |
| Input planes | 119 | 16 (Antichess needs fewer) |
| Scale | 20-40 blocks, billions of games | 12 blocks, thousands of games |

### Why Not Fork LC0?

- LC0's codebase assumes standard chess rules deeply
- Adding Antichess would require rewriting rule handling, terminal scoring, input encoding, and self-play
- GPL-3.0 licensing would constrain downstream use
- Python/PyTorch enables faster experimentation than C++

### References

- https://github.com/LeelaChessZero/lc0
- https://lczero.org/dev/lc0/architecture/
- https://lczero.org/dev/lc0/search/alphazero/
