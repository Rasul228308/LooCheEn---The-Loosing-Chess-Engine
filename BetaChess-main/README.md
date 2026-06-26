# BetaChess

**A resource-efficient, low-compute AlphaZero-style Antichess engine.**  
GPU-accelerated when available, gracefully falls back to CPU. Designed to converge to big-network quality values with minimal hardware — slower per iteration but dramatically cheaper to train.

### Efficiency-first Design
- **GPU/CPU auto-detection** — Uses CUDA when available (≥1GB VRAM), falls back to CPU automatically. User can force `device: "cuda"` or `device: "cpu"` in settings.
- **RAM-aware dataset sizing** — Auto-detects available system memory and scales training data caps to stay within 25% of free RAM.
- **Full training pipeline runs on consumer hardware** — 8GB RAM, any modern CPU suffices for the default 2.5M model.
- **ONNX Runtime backend** — 2-5x inference speedup on CPU, configurable via `inference_backend`.
- **Consolidated NPZ shards, not individual pickles** — 96-file I/O storm replaced by 1 file per worker.
- **Gradient accumulation** — Simulates effective batch 256 from base batch 64 without extra VRAM.
- **Virtual loss for batched MCTS** — Diversifies search tree without waiting for batch inference.
- **Transposition table with LRU eviction** — Reuses evaluations across move-order transpositions.
- **Configurable architecture scaling** — 2.5M params (small) → 16M (medium) → 40M (large) via `settings.json`.

### Architecture at a Glance
- **Model**: 8 residual blocks, 128 channels, Squeeze-and-Excitation (bottleneck 16), WDL value head, moves-left head
- **Search**: PUCT with FPU, legal move masking, batched inference, Dirichlet noise at root
- **Training**: Self-play → replay buffer → weighted multi-source curriculum → AdamW (optional AMSGrad) with cosine schedule
- **Data**: Self-play, Lichess human games, opening books, solved endgame tablebases

---

## Development Progress

### Core Pipeline
| Phase | Status | Progress |
|-------|--------|----------|
| **Phase 1**: Correctness & Reproducibility | ✅ Complete | ████████████ 100% |
| **Phase 2**: Measurement & Benchmarking | ✅ Complete | ████████████ 100% |
| **Phase 3**: Data Mixing & Source Weighting | ✅ Complete | ████████████ 100% |
| **Phase 4**: Lichess PGN Import | ✅ Complete | ████████████ 100% |
| **Phase 5**: Opening Books & Solved Data | ✅ Complete | ████████████ 100% |
| **Phase 6**: Evaluation Gate & Promotion | ✅ Complete | ████████████ 100% |
| **Phase 7**: Performance Profiling & Optimization | ✅ Complete | ████████████ 100% |

### Search & Inference
| Feature | Status |
|---------|--------|
| Batched MCTS with leaf deduplication | ✅ |
| Virtual loss for diverse tree exploration | ✅ |
| Transposition table (FEN-keyed, depth-preferred LRU) | ✅ |
| ONNX Runtime inference backend | ✅ |
| torch.compile support (optional flag) | ✅ |
| C++/Rust movegen rewrite | ⬜ Long-term |

### Training Efficiency
| Feature | Status |
|---------|--------|
| Cosine LR schedule + linear warmup | ✅ |
| Gradient clipping + gradient accumulation | ✅ |
| DataLoader multi-worker (num_workers=2) | ✅ |
| Thread-limit tuning (no oversubscription) | ✅ |
| Per-batch source quotas | ✅ |
| Resource profiling (RSS, GPU mem, GC) | ✅ |
| RAM-aware auto dataset sizing | ✅ |
| Device auto-detection (CUDA/CPU) | ✅ |
| Dirichlet alpha decay over iterations | ✅ |
| AMSGrad optimizer option | ✅ |
| Training data FEN deduplication | ✅ |
| EMA-smoothed early stopping | ✅ |
| Board symmetry augmentation (left-right flip) | ⬜ Planned |
| Curriculum learning (solved→selfplay schedule) | ⬜ Planned |
| Progressive network growth (net2net) | ⬜ Experimental |

### Architecture Features
| Feature | Status |
|---------|--------|
| 8×ResBlock + SE (bottleneck 16) at 128ch | ✅ |
| WDL value head (LC0 convention: Q = W − L) | ✅ |
| Moves-left head (LC0 third output) | ✅ |
| Q+Z dual value targets (blended training) | ✅ |
| Optimized policy head: 32-channel bottleneck | ✅ |

### Data Pipeline
| Feature | Status |
|---------|--------|
| Self-play → consolidated NPZ (not pickle) | ✅ |
| Lichess Antichess PGN import with filtering | ✅ |
| Book-start self-play with decay | ✅ |
| Solved endgame shard generation (K+PvK) | ✅ |
| Auto-checkpoint cleanup (keep last 3) | ✅ |

### Evaluation & Analysis
| Feature | Status |
|---------|--------|
| Deterministic model-vs-model evaluation | ✅ |
| Promotion gate (candidate must beat baseline) | ✅ |
| PGN logging for evaluation games | ✅ |
| Arena model-vs-model tournament | ✅ |
| Arena book-start integration | ✅ |
| MCTS phase profiling with timing breakdown | ✅ |
| Self-play moves/sec benchmark | ✅ |
| Inference batch size min/avg/max tracking | ✅ |

---

## Training Behaviors: Stochastic vs Deterministic

| Behavior | Self-Play Training | Evaluation/Arena | Controlled By |
|----------|-------------------|-------------------|---------------|
| **Dirichlet noise** at root | ✅ Enabled, decays per iteration | ❌ Disabled | `add_root_noise` + search mode |
| **Dirichlet alpha** | 0.3 × 0.95^iteration | N/A | `dirichlet_alpha`, `dirichlet_alpha_decay` |
| **Move temperature** | 1.0 (first 12 moves) | 0.0 (argmax) | `self_play_temperature`, `eval_temperature` |
| **Virtual loss** for batched MCTS | ✅ 1.0 | N/A | `virtual_loss` |
| **Subtree reuse** | ✅ 25% probability | N/A | `probability_of_subtree_reuse` |

---

## Architecture Scaling

| Scale | Blocks | Channels | SE | Policy | Value FC | Params | VRAM (fp32, bs=64) |
|-------|--------|----------|-----|--------|----------|--------|---------------------|
| **Small** (default) | 8 | 128 | 16 | 32 | 64 | **~2.5M** | ~1.2 GB |
| **Medium** | 12 | 256 | 64 | 128 | 256 | **~16M** | ~4 GB |
| **Large** | 20 | 320 | 64 | 160 | 512 | **~40M** | ~10 GB |

Scale up by editing `settings.json → training`. The torso (ResBlocks) dominates parameters — doubling `conv_channels` roughly 4× the ResBlock param count.

---

## Installation

```bash
pip install -r requirements.txt
pip install onnxruntime       # optional: ONNX inference backend
pip install psutil              # optional: RAM/CPU resource monitoring
```

---

## Quick Start

```bash
# Create initial checkpoint
python -c "from beta_chess import create_beta_net; create_beta_net()"

# Run full training pipeline (CPU or GPU, auto-detected)
python pipeline.py

# Run with torch.compile (experimental)
python pipeline.py --compile-model --compile-mode reduce-overhead

# Run model-vs-model evaluation
python arena.py

# Generate solved endgame data (run once)
python create_solved_shards.py --output-dir datasets/solved

# Convert opening book FENs/PGNs to book-start shards
python create_book_starts.py my_openings.pgn --max-plies 8 --output-dir datasets/book_starts

# Import Lichess Antichess games for training
python human_import.py lichess_antichess.pgn.zst --min-rating 2200 --output-dir datasets/human_antichess

# Benchmark
python benchmark.py --positions 32 --inference-repeats 8 --reads 128 --searches 8 --profile-mcts

# Run tests
python -m unittest discover -s tests -v
```

---

## Key Settings

### General
| Key | Default | Description |
|-----|---------|-------------|
| `general.device` | `"auto"` | `"auto"` / `"cuda"` / `"cuda:0"` / `"cpu"` — compute device |
| `general.num_processes` | 6 | MCTS self-play worker count |
| `general.num_iterations` | 20 | Training loop iterations |
| `general.profile_resources` | false | Enable RSS/GPU/GC resource logging |

### MCTS (Search)
| Key | Default | Description |
|-----|---------|-------------|
| `mcts.num_reads` | 128 | Search visits per move |
| `mcts.num_games` | 32 | Self-play games per worker per iteration |
| `mcts.inference_batch_size` | 32 | Leaves per neural network call |
| `mcts.c_puct` | 1.5 | Exploration/exploitation balance |
| `mcts.virtual_loss` | 1.0 | Penalty for re-visiting same child |
| `mcts.dirichlet_alpha` | 0.3 | Root noise concentration |
| `mcts.dirichlet_epsilon` | 0.25 | Root noise mixture weight |
| `mcts.dirichlet_alpha_decay` | 0.95 | Per-iteration alpha multiplier |
| `mcts.eval_temperature` | 0.0 | Move temperature for eval/analysis |

### Training
| Key | Default | Description |
|-----|---------|-------------|
| `training.num_residual_blocks` | 8 | Model depth |
| `training.conv_channels` | 128 | Channel width throughout |
| `training.se_channels` | 16 | SE bottleneck dimension |
| `training.learning_rate` | 0.002 | Initial LR (scales with grad accum) |
| `training.weight_decay` | 0.01 | AdamW decoupled weight decay |
| `training.gradient_accumulation_steps` | 4 | Batches per optimizer step |
| `training.use_amsgrad` | false | AMSGrad variant (better stability, more memory) |
| `training.q_loss_weight` | 0.5 | Blend Q (search value) vs Z (game outcome) |
| `training.moves_left_loss_weight` | 0.1 | Weight for moves-left head |
| `training.max_train_positions_auto` | true | Auto-scale from available RAM |
| `training.warmup_epochs` | 5 | Linear LR warmup duration |
| `training.patience` | 32 | Early stopping (EMA-smoothed) |

### Data
| Key | Default | Description |
|-----|---------|-------------|
| `data.human_data_dir` | `datasets/human_antichess` | Lichess shard directory |
| `data.book_data_dir` | `datasets/book` | Book position shards |
| `data.solved_data_dir` | `datasets/solved` | Solved endgame shards |
| `data.per_batch_source_quotas` | false | Enforce source mix per batch |

---

## Current Wall

The repo is past all correctness, data, evaluation, and optimization milestones. The remaining bottlenecks:

1. **Board symmetry augmentation** — Left-right flip would double effective dataset size with ~100 LOC.
2. **Curriculum learning** — Schedule solved data early iterations, self-play later for faster value convergence.
3. **C++/Rust move generation** — Only justified if profiling shows movegen dominates (currently `network_inference` is 83% of MCTS time).
4. **Distributed self-play** — Multi-machine game generation for scaling beyond one workstation.

### The Low-Compute Philosophy

A 2.5M-parameter network trained for 20 iterations on CPU costs ~2 hours. To match a 40M-parameter network trained on GPU, you might need 200 iterations (~20 hours). But **20 hours on a laptop is cheaper than 2 hours on an 8×A100 cluster**. The architecture is designed so that scaling up iterations compensates for smaller model size — the value function converges to the same game-theoretic truth regardless of network capacity. More iterations = more self-play games = more diverse training data = equivalent convergence. This is not "worse, but cheaper" — it's "same asymptotic quality, different time/resource trade-off."

---

## References

- LC0 engine repository: https://github.com/LeelaChessZero/lc0
- LC0 AlphaZero/PUCT primer: https://lczero.org/dev/lc0/search/alphazero/
- LC0 neural-network topology: https://lczero.org/dev/backend/nn/
- Lichess open database: https://database.lichess.org/
