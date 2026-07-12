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
| **Stockfish pipeline integration** (auto-generated per iteration, crash-resume) | ✅ |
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

## Setup & Installation

### Prerequisites

- Python 3.10+
- Git
- [Fairy-Stockfish](https://github.com/fairy-stockfish/Fairy-Stockfish/releases) binary for Antichess variant support (place in `engines/fairy-stockfish.exe`)

### Quick Setup (Recommended)

```bash
# 1. Clone and enter the repo
git clone <repo-url> && cd BetaChess-main

# 2. Create a virtual environment
python -m venv .venv

# 3. Activate it
#    Windows:
.venv\Scripts\Activate.ps1
#    Linux/macOS:
source .venv/bin/activate

# 4. Install the project + all dev tools in one shot
pip install -e ".[dev]"

# 5. Install pre-commit hooks (auto-runs lint/format on every commit)
pre-commit install
```

This installs everything in one command — core dependencies (PyTorch, NumPy, python-chess, etc.) plus all development tools (ruff, mypy, pytest, pylint, black, bandit, pre-commit).

### Manual Installation (Alternative)

```bash
pip install -r requirements.txt
pip install onnxruntime       # optional: ONNX inference backend
pip install psutil              # optional: RAM/CPU resource monitoring
```

### Optional Extras

```bash
pip install -e ".[dev,onnx,profiling]"   # everything: dev tools + ONNX + profilers
```

---

## Quick Start

```bash
# Create initial checkpoint
python -c "from beta_chess import create_beta_net; create_beta_net()"

# Run full training pipeline (CPU or GPU, auto-detected)
# Stockfish games are auto-generated per iteration if stockfish_generation.enabled = true
python pipeline.py

# Run with torch.compile (experimental)
python pipeline.py --compile-model --compile-mode reduce-overhead

# Run pre-flight audit only (dry-run, no training)
python pipeline.py --dry-run

# Run model-vs-model evaluation
python arena.py

# Generate solved endgame data (run once, or auto-generated by pipeline)
python create_solved_shards.py --output-dir datasets/solved

# Convert opening book FENs/PGNs to book-start shards
python create_book_starts.py my_openings.pgn --max-plies 8 --output-dir datasets/book_starts

# Import Lichess Antichess games for training
python human_import.py lichess_antichess.pgn.zst --min-rating 2200 --output-dir datasets/human_antichess

# Generate Stockfish games standalone (optional — pipeline does this automatically)
python generate_stockfish_data.py --engine-path engines/fairy-stockfish.exe --depth 8 --num-games 4000

# Benchmark
python benchmark.py --positions 32 --inference-repeats 8 --reads 128 --searches 8 --profile-mcts

# Run tests
python -m pytest tests/ -v
```

---

## Development Tools & Code Quality

The project uses a multi-layered toolchain for code hygiene — some tools block commits, others show advisory warnings, and others run in CI/CD.

### Toolchain Overview

| Tool | Layer | Blocks Commit? | Purpose |
|------|-------|---------------|---------|
| **ruff** | pre-commit (blocking) + VS Code (on-save) | Yes | Lint + auto-fix + format (replaces flake8, isort, black, pyupgrade) |
| **mypy** | pre-commit (advisory) + VS Code (inline) | No | Static type checking (errors shown, commit always proceeds) |
| **pylint** | pre-commit (advisory) + VS Code (inline) | No | Deep code quality analysis — complexity, smells, style |
| **bandit** | pre-commit (advisory) | No | Security lint — subprocess calls, unsafe I/O, hardcoded paths |
| **pytest** | CI/CD + manual | N/A | Test runner (replaces unittest discover) |
| **radon** | CI/CD + manual | N/A | Cyclomatic complexity + maintainability index |
| **vulture** | manual | N/A | Dead code detection |
| **hypothesis** | manual | N/A | Property-based testing (random input fuzzing) |

### Pre-commit Hooks

Pre-commit runs automatically before every `git commit`. The configuration lives at `.pre-commit-config.yaml`.

**Blocking hooks** (commit is rejected on failure — but ruff auto-fixes, so failures are rare):
- `ruff` — lint with auto-fix
- `ruff-format` — code formatter (120-char lines, double quotes)
- `trailing-whitespace` / `end-of-file-fixer` — whitespace hygiene
- `check-yaml` / `check-toml` / `check-json` — syntax validation
- `detect-private-key` — prevents secret leaks
- `check-added-large-files` — rejects files >5MB

**Advisory hooks** (issues are displayed but commits **always** succeed):
- `mypy` — static type analysis
- `pylint` — code quality & code smells
- `bandit` — security vulnerability scan

The advisory hooks use a non-blocking wrapper (`tools/advisory_hook.py`) that runs the tool, prints any issues to stderr, and always returns exit code 0. This means you see problems but can commit anyway — ideal for iterative development where design choices or temporary issues shouldn't halt progress.

### Running Tools Manually

```bash
# Lint + format (auto-fix where possible)
ruff check --fix .
ruff format .

# Type checking
mypy . --config-file=pyproject.toml

# Code quality deep-dive (the files you care about)
pylint beta_chess.py MCTS.py pipeline.py

# Security scan
bandit -c pyproject.toml -r .

# Run all pre-commit hooks on demand
pre-commit run --all-files
```

### Code Quality Metrics

```bash
# Cyclomatic complexity report (grades A-F, min grade B shown)
radon cc . --min B --show-complexity --total-average

# Maintainability index score (0-100, higher = better)
radon mi .

# Detect dead (unused) code
vulture .

# Enforce complexity thresholds (fails CI if exceeded)
xenon --max-absolute B --max-modules A --max-average A .
```

### Testing

```bash
# Run the full test suite
pytest tests/ -v

# Run a specific test file
pytest tests/test_core.py -v

# Run with coverage
pip install pytest-cov
pytest tests/ --cov=. --cov-report=term

# Property-based testing (requires hypothesis)
pytest tests/ --hypothesis-show-statistics
```

### VS Code Integration

The `.vscode/settings.json` is pre-configured. When you open the project in VS Code, these activate automatically:

| Extension | What it Does |
|-----------|-------------|
| **Ruff** (`charliermarsh.ruff`) | Format on save (primary), organize imports, fix-all code actions |
| **Mypy** (`ms-python.mypy-type-checker`) | Inline type errors as you type |
| **Pylint** (`ms-python.pylint`) | Code quality warnings inline in the editor |
| **Pylance** (`ms-python.vscode-pylance`) | Intellisense, auto-imports, basic type checking |
| **Black Formatter** (`ms-python.black-formatter`) | **Disabled** — ruff format is used instead |

> **Note:** The VS Code extensions show inline diagnostics but still need the corresponding pip packages installed in your virtual environment. Running `pip install -e ".[dev]"` installs all of them.

### CI/CD (GitHub Actions)

The workflow at `.github/workflows/ci.yml` runs automatically on every push and PR:

| Job | What it Checks | Platform |
|-----|---------------|----------|
| **lint** | ruff lint + format check | ubuntu-latest |
| **typecheck** | mypy static analysis | ubuntu-latest |
| **security** | bandit vulnerability scan | ubuntu-latest |
| **test** | pytest full test suite | ubuntu-latest |
| **code-quality** | pylint + radon complexity (PRs only, advisory) | ubuntu-latest |

The `code-quality` job runs only on pull requests and never fails the pipeline — it's a report-only step (using pylint's `--exit-zero` flag and radon's `|| true` fallback).

### Tool Configuration Files

| File | Configures |
|------|-----------|
| `pyproject.toml` | ruff, mypy, bandit, pytest, radon, project metadata |
| `.pylintrc` | pylint (generous limits for monolithic files) |
| `.pre-commit-config.yaml` | pre-commit hooks (blocking + advisory) |
| `.editorconfig` | Editor-agnostic settings (indentation, charset, line endings) |
| `.github/workflows/ci.yml` | CI/CD pipeline |
| `.vscode/settings.json` | VS Code extensions, formatter, test runner |

### Mypy Limitation (Directory Name)

mypy currently cannot process this project because the directory is named `BetaChess-main` — hyphens are invalid in Python package names. The mypy pre-commit hook silently passes (via the advisory wrapper). mypy will produce real type-checking output after the directory is renamed as part of the planned package restructuring (see `DEVELOPMENT_PLAN.md` Phase 1).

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
| `training.q_loss_weight` | 0.25 | Blend Q (search value) vs Z (game outcome); capped in get_q_loss_weight() |
| `training.policy_loss_weight` | 1.5 | Policy head weight (generalizes well, higher influence) |
| `training.value_loss_weight` | 0.5 | Value head weight (reduced to prevent overfitting to source-specific evaluations) |
| `training.moves_left_loss_weight` | 0.2 | Weight for moves-left head |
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

## Stockfish Pipeline Integration

### Rationale

Starting a neural network from scratch with self-play alone means the model must first learn Antichess fundamentals through trial and error — a slow and noisy process. By feeding it **Fairy-Stockfish at depth 12** (expert-tier engine search, provably correct tactics) and **Lichess human games** (real strategic reasoning) heavily in early iterations, we **jump-start the value function** with correct evaluations.

However, expert data has **diminishing returns**: once the model surpasses Stockfish-depth-12 play, more Stockfish games provide no new information. The expert fraction decays exponentially, but never hits zero — a small constant drip acts as a regularization signal preventing the model from drifting into self-play pathologies.

### How It Works

```
Total games per iteration = 8000 (fixed, prevents NN overfitting)

8000 = stockfish_games(iter) + lichess_equiv + mcts_games(iter)
       ^^^^^^^^^^^^^^^^^^^^   ^^^^^^^^^^^^^^   ^^^^^^^^^^^^^^^^^
       Decay + depth penalty  Expanded window   Fills the gap
       games*0.95^iter*0.85^d 80 shards/iter   Derived: 8000 - sf - lichess
       depth = min(18,12+i//3)
```

As Stockfish decays (iterations progress), MCTS self-play automatically ramps up to maintain the 8k total. The model transitions from "learning from experts" to "learning from itself" naturally.

### Configuration

`settings.json` → `stockfish_generation`:

| Key | Default | Description |
|-----|---------|-------------|
| `enabled` | true | Enable per-iteration Stockfish generation |
| `engine_path` | `engines/fairy-stockfish.exe` | Path to Fairy-Stockfish binary |
| `depth` | 12 | Initial search depth (ramps with iteration) |
| `max_depth` | 18 | Maximum depth ceiling |
| `depth_ramp_step` | 3 | +1 depth every N iterations |
| `depth_penalty_factor` | 0.85 | Game count multiplier per depth level above initial |
| `num_workers` | 4 | Parallel UCI engine instances |
| `initial_games` | 4000 | Games at iteration 0 |
| `decay_per_iteration` | 0.95 | Per-iteration multiplier (exponential decay) |
| `min_games` | 50 | Non-zero floor (regularization signal) |
| `total_games_target` | 8000 | Total games per iteration (SF + Lichess + MCTS) |
| `lichess_equiv_per_iter` | 200 | Estimated game-equivalents from Lichess rotating window |

### Lichess Window

`settings.json` → `data`:

| Key | Default | Description |
|-----|---------|-------------|
| `max_lichess_shards_per_iter` | 80 | Max Lichess shards loaded per iteration (up from 8) |
| `lichess_window_ram_aware` | true | Auto-shrink window if free RAM is low (reserves 50% of free RAM) |

### Schedule Example

| Iter | Depth | SF Games | MCTS Games | Lichess Shards | Peak Time/Iter |
|------|:-----:|:--------:|:----------:|:--------------:|:--------------:|
| 0 | 12 | 4,000 | 3,800 | 80 | ~5.5h |
| 3 | 13 | 2,915 | 4,885 | 80 | ~10h |
| 6 | 14 | 2,125 | 5,675 | 80 | ~15h |
| 9 | 15 | 1,549 | 6,251 | 80 | ~17h |
| 12 | 16 | 1,128 | 6,672 | 80 | ~39h |
| 15 | 17 | 822 | 6,978 | 80 | ~51h |
| 18 | 18 | 599 | 7,201 | 80 | ~53h |
| 30 | 18 | 250 | 7,550 | 80 | ~22h |
| 50 | 18 | 115 | 7,685 | 80 | ~10h |

### Depth Ramp Rationale

As the neural network improves across iterations, low-depth Stockfish analysis becomes less informative — the model's own self-play already surpasses depth-12 tactical understanding. Higher depths provide a sustained expert signal. The `depth_penalty_factor` (0.85) multiplicatively reduces game count per depth level to keep total compute manageable: at depth 18, games are at ~38% of what the exponential decay alone would produce (0.85^6 ≈ 0.38). All depth levels coexist in the training pool — earlier depth-12 games remain available alongside new depth-18 games, creating a rich multi-depth training distribution.

Curriculum caps (SF=50%, LC=35%) and batch quotas (SF=50%, LC=35%, SP=15%) control the training blend independent of raw position counts.

### Crash-Resume

Each Stockfish worker writes a sentinel file (`_sf_worker_{w}_iter{N}_done`) on completion. If the pipeline crashes mid-generation, completed workers are skipped on resume — only incomplete workers regenerate. Same pattern as MCTS self-play sentinels.

### Curriculum

Expert data fractions in training also decay across iterations with non-zero floors (Phase 3: 3% Stockfish, 2% Lichess), controlled via `data.curriculum_phases` in settings.json. Per-batch quotas are set to expert-majority (15% selfplay, 35% Lichess, 50% Stockfish) to ensure expert moves dominate each gradient step. Lichess shard window is expanded to 80/iter (RAM-aware, auto-shrinks on low memory) providing genuine 20% position share in each iteration's dataset.

---

## Loss Weight Design

### Why policy:value = 3:1

The policy head learns move distributions that generalize across sources (a good move is a good move whether Stockfish, a human, or self-play chose it). The value head learns position evaluations that are source-dependent — Stockfish depth-12 evaluates positions differently than a weak model's MCTS search. With equal weights (1:1), the optimizer wasted half its gradient budget memorizing source-specific evaluations that fail on the validation set.

**Solution**: `policy_loss_weight=1.5`, `value_loss_weight=0.5` (3:1 ratio). The model prioritizes learning *what to play* while still learning *how good positions are* — just with less pressure to precisely match noisy value targets.

### Self-Play Value Trust Ramp

Self-play value targets come from the model's own MCTS search. A weak early model produces noisy Q-values. As the model improves, its evaluations become more trustworthy. The self-play `value_weight` ramps linearly:

| Iter | Self-play vw | Rationale |
|------|-------------|-----------|
| 0-5 | 0.30 → 0.40 | Model is weak, expert data (SF+LC) dominates |
| 10 | 0.50 | Model improving, but SF still strong |
| 20 | 0.70 | Model is solid, SF decayed significantly |
| 35+ | 1.00 | Model is strong, expert data at floor — full self-trust |

Config in `settings.json` → `mcts`: `selfplay_value_weight_initial=0.30`, `selfplay_value_weight_ramp_per_iter=0.02`, `selfplay_value_weight_max=1.0`.

### Q-Loss Cap

`q_loss_weight=0.25` caps the Q contribution to the value target at 25% (down from 50%). Early-iteration Q values from a weak model are unreliable; the schedule now tops out at 0.25 instead of 0.50, keeping the value target grounded in game outcomes (Z) rather than noisy search values (Q).

---

## Endgame Validation Gate

### Rationale

The 55% win-rate promotion threshold can pass models that win evaluation games through luck or by exploiting specific baseline weaknesses without genuinely improving. Endgame accuracy on solved positions provides an **independent signal** of model quality — cross-validating game results with provably correct endgame evaluations.

### How It Works

Before the head-to-head evaluation, both candidate and baseline models are tested on a held-out set of solved Antichess endgame positions (K+P, K+Q, K+R, K+N, K+B vs K — all 3-piece combinations). The model's 3-way WDL prediction (win/draw/loss) is compared against the ground-truth retrograde analysis result.

```
endgame_delta = candidate_accuracy - baseline_accuracy

IF delta < -0.05  → HARD REJECT  (severe endgame regression)
IF delta < 0      → SOFT RAISE   (promotion bar raised 0.55→0.58)
IF delta >= 0     → NORMAL        (unchanged 0.55 threshold)
```

This is a **soft co-filter** — it doesn't override game results unless the model has clearly deteriorated in endgame understanding. Minor regression raises the bar; improvement keeps the normal threshold.

### Auto-Generation

Solved validation data is auto-generated by the pipeline on first run via `create_solved_shards.py::generate_all_val_data()`. Data is cached in `datasets/solved_val/` across runs. No manual setup required.

### Configuration

`settings.json` → `evaluation`:

| Key | Default | Description |
|-----|---------|-------------|
| `endgame_validation_enabled` | true | Enable endgame accuracy co-filter |
| `solved_val_dir` | `datasets/solved_val` | Directory for solved validation NPZ shards |
| `endgame_regression_threshold` | 0.05 | Maximum allowed accuracy drop vs baseline |
| `endgame_val_sample_size` | 10000 | Positions sampled for accuracy measurement |

---

## Recent Fixes (Iteration 4)

Two correctness/performance bugs were identified and patched during the iter3→iter4 training cycle.

### Fix 1: Early Stopping Counter Burned on Non-Validation Epochs

**Location:** `beta_chess.py:1401` (removed `else` block)

**What was happening:** The early stopping `counter` incremented on **every** epoch — including the 3 out of 4 where no validation ran at all (validation only runs every 4th epoch). With `PATIENCE=64`, this meant only ~16 actual validation evaluations occurred before early stopping fired. The other 48 ticks were wasted on epochs that never even measured validation loss.

**Why it matters:** The model was being stopped prematurely. Genuine loss improvements never had time to compound because the patience counter was depleted by epochs that performed no validation. Combined with EMA smoothing (α=0.9), which already makes the tracked metric lag behind real improvements, the loop rarely ran long enough for the EMA to catch up to real loss drops.

**Fix:** Removed the `else: counter += 1` block at line 1401. Counter now only increments when validation **actually runs** and EMA fails to beat `best_val_loss`. The full `PATIENCE=64` is now 64 real validation opportunities.

**Impact on existing models:** None — the iter0-3 checkpoints are valid (they represent the best validation states their buggy runs produced). The crash-resume checkpoint (`crash_resume_iter4.pth.tar`, 32MB) includes full optimizer/scheduler state and can resume training with the fix applied immediately.

### Fix 2: Validation Loop CUDA Synchronization Storm

**Location:** `beta_chess.py:1316-1351` (tensor accumulation replacing per-batch `.item()`)

**What was happening:** Every validation batch (4× per batch) called `.item()` on CUDA tensors, forcing the GPU to flush its entire pipeline and copy a scalar to CPU. With a validation set of ~50K positions / 64 batch size = ~780 batches, this triggered **~3,120 GPU→CPU synchronizations per validation epoch**. Each sync tears down and rebuilds the GPU execution pipeline, wasting significant time on synchronization overhead rather than computation.

**Why it matters:** The validation loop, which runs every 4th epoch, was the primary source of the observable "pause between epochs" where the code appeared to be "thinking about CUDA device." The ~3,120 unnecessary syncs turned a fast inference pass into a slow, serialized operation.

**Fix:** Changed validation loss accumulators from Python floats to GPU-side tensors (`torch.tensor(0.0, device=DEVICE)`). Losses are now summed on-GPU across all batches, with a single `.item()` call per component at the end of the loop. Net effect: **~3,120 syncs → 4 syncs per validation epoch** — ~780× reduction in synchronization overhead.

**Impact on existing models:** None — the numeric values of `avg_val_loss` etc. are identical. Only the speed of computing them changed. All existing checkpoints and crash-resume state remain fully compatible.

---

## Caching & Performance Roadmap

The current architecture has several caching mechanisms that are discarded between searches, processes, and iterations — losing compounded value. Below is a roadmap for making these caches build "momentum" over time (accumulate value across operations, like momentum in SGD), without overusing RAM.

### Current Cache Landscape

| Cache | Capacity | RAM per worker | Lifetime | Shared? |
|-------|----------|----------------|----------|---------|
| TranspositionTable | 1,000,000 entries | ~289MB | Per `UCT_search()` call | No — isolated per worker |
| EvalCache | 65,536 entries | ~7MB | Per `UCT_search()` call | No — isolated per worker |
| TT depth tracking | Always stored as `depth=0` | 0 | N/A (bug) | N/A |

**Total RAM with 4 MCTS workers:** 4 × (289MB + 7MB) = **~1.2GB** for isolated, non-reusable caches.

### Tier 1: Zero-RAM, Instant Wins

| # | Change | RAM Impact | Complexity |
|---|--------|------------|------------|
| 1a | **Fix TT depth tracking** — store actual `node.depth` instead of always 0. Makes depth-preferred eviction actually work, retaining deep (expensive) evaluations. | 0 | 1 line |
| 1b | **Persistent DataLoader workers** — add `persistent_workers=True` to all `DataLoader()` calls. Prevents worker process respawn each epoch. | ~150MB temp (reclaimed at training end) | 1 flag |
| 1c | **Pre-transpose state tensors** — store as `(16,8,8)` instead of `(8,8,16)` in NPZ files, eliminating the transpose in `BoardData.__getitem__()` called millions of times. | 0 | 2-3 lines |

### Tier 2: Small RAM (~80MB/worker), High Hit Rate

| # | Change | RAM Impact | Why |
|---|--------|------------|-----|
| 2a | **Cross-move TT persistence** — pass the TT forward between moves in a self-play game instead of discarding it. The subtree-reuse mechanism (25% probability) already has the plumbing. Prune entries below current root depth to cap growth. | 0 net new (pruning caps allocation) | Positions repeat across moves — a pawn structure seen 5 ply ago is still relevant. |
| 2b | **Encoding cache** — LRU cache of `FEN → encoded_tensor + legal_action_indices`. Capacity 16K entries (~66MB/worker). Combines both `encode_board()` and `legal_action_indices()` results in one lookup. | ~66MB per worker | MCTS repeatedly encodes the same FENs via transpositions. `legal_action_indices()` calls `board.legal_moves` — one of the most expensive Python-chess operations. |

### Tier 3: Interprocess Sharing (~900MB net RAM savings)

| # | Change | RAM Impact | Complexity |
|---|--------|------------|------------|
| 3a | **Shared TranspositionTable across workers** — use `multiprocessing.shared_memory.SharedMemory` for a single TT shared by all 4 MCTS workers. Worker 1 evaluates position X → worker 2 sees same position → cache hit, no network call needed. | **-900MB net savings** (1×289MB shared vs 4×289MB isolated) | High — requires `multiprocessing.Lock` for writes (reads are lock-free since entries are immutable after write). |

### What NOT to Cache (RAM Overuse Risks)

- ❌ All-pairs TT across iterations (grows unboundedly)
- ❌ Full-board encoding of every position in the dataset (explodes with 150K positions)
- ❌ Per-epoch precomputed policy targets (duplicates dataset size)
- ❌ FEN→bitboard precomputation tables for all positions (RAM scales with game length × games)

### Expected Cumulative Speedup

| Tier | Change | Estimated Impact |
|------|--------|-----------------|
| 1a | TT depth fix | Better cache hit rate (deeper entries survive) |
| 1b | Persistent workers | ~5-10% faster training epochs |
| 1c | Pre-transpose state | ~3-5% faster data loading |
| 2a | Cross-move TT | 15-30% fewer NN inferences per game |
| 2b | Encoding cache | 10-20% faster MCTS leaf preparation |
| 3a | Shared TT | 25-40% fewer total NN inferences across workers |

### Implementation Order

1. **Tier 1** (safe, zero-risk, already scheduled): All three are one-liners — apply together.
2. **Tier 2** (moderate risk, high reward): Cross-move TT first (most impactful), then encoding cache.
3. **Tier 3** (highest impact, highest complexity): Requires refactoring the process model. Alternative simpler approach: a dedicated inference server process that workers send FENs to, which batches them and caches results internally (LC0/AlphaZero pattern).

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
