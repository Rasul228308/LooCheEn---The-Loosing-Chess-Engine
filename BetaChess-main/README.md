# BetaChess

**A resource-efficient AlphaZero-style Antichess engine.**

GPU-accelerated when available, gracefully falls back to CPU. Designed to converge to strong play with minimal hardware — trades iteration speed for dramatically lower compute cost.

---

## Quick Links

| Document | Content |
|----------|---------|
| [CONTRIBUTING.md](CONTRIBUTING.md) | Dev environment, tools, testing, pre-commit, CI/CD |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Encoding design, min-cut methodology, caching strategy, LC0 comparison |
| [DEVELOPMENT_PLAN.md](DEVELOPMENT_PLAN.md) | Known bugs, implementation phases, prioritized next steps |

---

## Features

- **AlphaZero-style architecture** — 12 residual blocks, 256 channels, Squeeze-and-Excitation, WDL value head, moves-left head (~16M params default, scalable to 40M)
- **PUCT search** — FPU, legal move masking, batched inference, Dirichlet noise, transposition table
- **Multi-source training** — Self-play + Stockfish (Fairy-Stockfish) + Lichess human games + solved endgames + opening books
- **Hardware-aware** — Auto-detects CUDA/CPU, auto-scales dataset size from available RAM, ONNX runtime backend
- **Promotion gate** — Only promotes models that beat the baseline; endgame validation as co-filter

## Setup & Installation

```bash
# 1. Create virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1     # Windows
source .venv/bin/activate      # Linux/macOS

# 2. Install project + dev tools
pip install -e ".[dev]"

# 3. Install pre-commit hooks
pre-commit install
```

For full setup details (VS Code integration, all dev tools, CI/CD) see [CONTRIBUTING.md](CONTRIBUTING.md).

## Quick Start

```bash
# Create initial checkpoint
python -c "from beta_chess import create_beta_net; create_beta_net()"

# Run full training pipeline
python pipeline.py

# Dry-run audit (no training)
python pipeline.py --dry-run

# Run tests
pytest tests/ -v

# Benchmark
python benchmark.py --positions 32 --inference-repeats 8 --reads 128 --searches 8 --profile-mcts
```

## Key Settings

All configuration lives in `settings.json`. These are the actual current defaults:

### General

| Key | Default | Description |
|-----|---------|-------------|
| `general.device` | `"auto"` | `"auto"` / `"cuda"` / `"cpu"` |
| `general.num_processes` | `4` | MCTS self-play worker count |
| `general.num_iterations` | `60` | Training loop iterations |
| `general.profile_resources` | `false` | RSS/GPU/GC resource logging |

### MCTS (Search)

| Key | Default | Description |
|-----|---------|-------------|
| `mcts.num_reads` | `400` | Search visits per move |
| `mcts.num_games` | `2048` | Self-play games per iteration |
| `mcts.inference_batch_size` | `64` | Leaves per neural network call |
| `mcts.c_puct` | `1.5` | Exploration/exploitation balance |
| `mcts.virtual_loss` | `1.0` | Penalty for re-visiting same child |
| `mcts.dirichlet_alpha` | `0.3` | Root noise concentration |
| `mcts.dirichlet_epsilon` | `0.25` | Root noise mixture weight |
| `mcts.dirichlet_alpha_decay` | `0.95` | Per-iteration alpha multiplier |
| `mcts.eval_temperature` | `0.0` | Move temperature for evaluation |

### Training

| Key | Default | Description |
|-----|---------|-------------|
| `training.num_residual_blocks` | `12` | Model depth |
| `training.conv_channels` | `256` | Channel width throughout torso |
| `training.se_channels` | `64` | SE bottleneck dimension |
| `training.learning_rate` | `0.002` | Initial LR |
| `training.weight_decay` | `0.01` | AdamW decoupled weight decay |
| `training.batch_size` | `256` | Samples per step |
| `training.gradient_accumulation_steps` | `1` | Batches per optimizer step |
| `training.num_epochs` | `256` | Max epochs per iteration |
| `training.warmup_epochs` | `5` | Linear LR warmup |
| `training.patience` | `32` | EMA-smoothed early stopping |
| `training.policy_loss_weight` | `1.5` | Policy head loss weight |
| `training.value_loss_weight` | `0.5` | Value head loss weight |
| `training.q_loss_weight` | `0.25` | Q (search) vs Z (outcome) blend |
| `training.moves_left_loss_weight` | `0.2` | Moves-left head weight |

## Architecture Scaling

| Scale | Blocks | Channels | SE | Params | Default? |
|-------|--------|----------|-----|--------|----------|
| **Medium** (default) | 12 | 256 | 64 | **~16M** | Yes |
| Small | 8 | 128 | 16 | **~2.5M** | No |
| Large | 20 | 320 | 64 | **~40M** | No |

Edit `settings.json → training` to rescale.

---

## Training Behaviors

| Behavior | Self-Play | Evaluation | Controlled By |
|----------|----------|------------|---------------|
| Dirichlet noise at root | Enabled | Disabled | `add_root_noise` + search mode |
| Dirichlet alpha | 0.3 × 0.95^iteration | N/A | `dirichlet_alpha`, `dirichlet_alpha_decay` |
| Move temperature | 1.0 (first 12 moves) | 0.0 (argmax) | `self_play_temperature`, `eval_temperature` |
| Virtual loss | 1.0 | N/A | `virtual_loss` |
| Subtree reuse | 25% | N/A | `probability_of_subtree_reuse` |

---

## Stockfish Pipeline

Fairy-Stockfish generates expert Antichess data to jump-start the value function. The expert fraction decays exponentially as the model improves, transitioning from "learn from experts" to "learn from itself."

### Controls

`settings.json → stockfish_generation`:

| Key | Default | Description |
|-----|---------|-------------|
| `enabled` | `true` | Auto-generate per iteration |
| `engine_path` | `engines/fairy-stockfish.exe` | UCI executable |
| `depth` | `12` | Initial search depth |
| `max_depth` | `18` | Depth ceiling |
| `depth_ramp_step` | `3` | +1 depth every N iterations |
| `depth_penalty_factor` | `0.85` | Game count multiplier per depth above initial |
| `num_workers` | `4` | Parallel UCI instances |
| `initial_games` | `4000` | Games at iteration 0 |
| `decay_per_iteration` | `0.95` | Exponential decay factor |
| `min_games` | `50` | Non-zero floor |
| `total_games_target` | `8000` | Total games/iteration (SF + MCTS + Lichess) |

### Schedule Example

| Iter | Depth | SF Games | MCTS |
|------|------:|:--------:|:----:|
| 0 | 12 | 4,000 | ~3,800 |
| 6 | 14 | 2,125 | ~5,675 |
| 12 | 16 | 1,128 | ~6,672 |
| 30 | 18 | 250 | ~7,550 |

### Crash-Resume

Each worker writes a sentinel file on completion. If the pipeline crashes, completed workers are skipped on resume.

---

## Loss Weight Design

**Policy:Value = 3:1** (`policy_loss_weight=1.5`, `value_loss_weight=0.5`). The policy head learns move distributions that generalize across data sources. The value head learns position evaluations that are source-dependent — lower weight prevents overfitting to noisy value targets.

### Self-Play Value Trust Ramp

As the model improves across iterations, its own MCTS evaluations become more trustworthy:

| Iter | Self-play value weight |
|------|------------------------|
| 0-5 | 0.30 → 0.40 |
| 10 | 0.50 |
| 20 | 0.70 |
| 35+ | 1.00 |

Config: `selfplay_value_weight_initial=0.30`, `ramp_per_iter=0.02`, `max=1.0`.

---

## Endgame Validation Gate

A soft co-filter for the promotion gate. Before head-to-head evaluation, both candidate and baseline are tested on solved 3-piece Antichess endgame positions:

| Delta vs Baseline | Effect |
|-------------------|--------|
| < −0.05 | Hard reject (severe regression) |
| < 0 | Soft raise (promotion bar 0.55 → 0.58) |
| ≥ 0 | Normal (unchanged 0.55 threshold) |

Auto-generated on first run via `create_solved_shards.py`. Configuration in `settings.json → evaluation`.

---

## Training Methodology Notes (from the POC runs)

Practical findings for anyone training this model, in order of importance.

### 1. Measure strength, not just loss
Val loss is a poor judge here — it plateaued across iterations while actual play strength changed a lot. The per-iteration arena (`benchmark.py`) is the real signal. Run it (gated by `benchmark.enabled`) and read `bench_score` in `poc_metrics.jsonl`.

### 2. Without a promotion gate, quality collapses
Each iteration overwrites the previous checkpoint, so a bad candidate (one overfit iteration) can replace a good model — we measured a single iteration regressing from parity to a 0-60 sweep. The `benchmark.carry_forward_floor` gate fixes this: if the candidate scores below the floor against its baseline, the baseline is copied forward instead. Treat this gate as required, not optional.

### 3. The value head needs search-useful targets, not noisy outcomes
Lichess game outcomes are blunder-decided, so the value head never learns to predict them (calibration stays ≈ chance). What DID help: deeper self-play generation reads (`mcts.num_reads` 200+), which let MCTS produce search-useful q-targets. After that the model beat its own value-zeroed twin decisively (22-0) — the value head now guides search even though outcome calibration is still ≈ chance. When judging the value head, use the value-zeroed benchmark delta, not lichess-outcome accuracy.

### 4. LC0-style training: right principle, wrong "4 epochs × 100 iterations"
LC0's process is continuous small steps over a rolling buffer of fresh self-play — that is the right anti-overfit, anti-collapse model. But:
- 100 full self-play iterations is a compute wall on a single low-VRAM GPU (self-play dominates runtime).
- With a mostly recycled training window, many small iterations just re-pass the same positions — not LC0's fresh-data stream.
- Small steps change stability, not the value-target signal ceiling.
Recommended middle ground: fixed ~8-16 epochs per iteration (drop early stopping), ~30-50 iterations, cap replay to recent ~3-5 iterations (rolling buffer), keep the carry-forward gate.

### 5. Diagnostics
`activation_analysis.py` renders per-layer activation stats (dead %, participation ratio via SVD), weight/gradient norms, and value calibration into `diagnostics/`. Enable `diagnostics.log_activations` during training for per-epoch layer stats in TensorBoard. Findings from a run: no dead neurons, a healthy torso that plateaus, and a collapsed SE bottleneck (participation ratio ~2-7 of 16) — worth watching when scaling the model.

---

## References

- LC0 repo: https://github.com/LeelaChessZero/lc0
- LC0 architecture: https://lczero.org/dev/lc0/architecture/
- LC0 search: https://lczero.org/dev/lc0/search/alphazero/
- Lichess database: https://database.lichess.org/
