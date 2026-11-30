# BetaChess

**A resource-efficient AlphaZero-style Antichess engine.**

GPU-accelerated when available, gracefully falls back to CPU. Designed to converge to strong play with minimal hardware — trades iteration speed for dramatically lower compute cost.

---

## Current State (2026-11-30)

The active work is human-only supervised pretraining plus read-only strength
diagnostics. The POC self-play loop described in older revisions is not the
current run path.

| Item | Current state |
|------|---------------|
| Production reference | `model_data/current_net_b8c128_iter236.pth.tar` is pinned. No promotion or pointer change: `training_checkpoint.json` still reads `last_completed_iteration: 235`. |
| Best human-only checkpoint | `model_data/full4_iter1.pth.tar` — 52,000 steps, validation CE `1.425459`, top-1 `0.515068`, top-5 `0.840714`; `+197.1` Elo over iter236 (95% CI `+132.7` to `+261.5`). |
| Latest training run | full5-lite B stopped itself at 15,000 of 50,000 steps. Gate **FAIL**: validation CE `1.445534` versus required `<= 1.420459`; pooled Elo `-16.8` versus full4 (95% CI `-40.1` to `+6.4`). No promotion. |
| Latest source change | `5272a0c` (2026-11-28) adds `forced_chain_max` (default `64`) to cap the native forced-chain walk. `forced_chain` remains default off and is not yet passed by `_mcts_params()`. |
| Latest diagnostics | S1-S5 play-strength report (2026-11-26): search helps monotonically (`100 < 400 < 1600` reads); the value head has ranking signal (AUC ~`0.73`) but poor calibration; raw policy is only about `+7` Elo over a random legal mover. |
| Not approved | Value pilot V0/V1/V2 (2026-11-26 proposal) is documentation only. No training, promotion, or pointer change is authorized. |

Historical microbenchmark headlines (including the old `176x` tensor-speedup
claim) are not current end-to-end training or playing-strength measurements.
Use the run reports and the numbers above instead.

---
## Project Structure

- **Source**: `BetaChess-main/` (tracked git repository)
- **Workspace root**: `/home/youpiter/work/betachess/`
- **Code**: `BetaChess-main/beta_chess/`, `BetaChess-main/tools/`, `BetaChess-main/pipeline.py`
- **Tests**: `BetaChess-main/tests/`
- **Runtime data**: `diagnostics/`, `runs/`, `logs/`, `datasets/`, `model_data/` (gitignored)

---
## Quick Links

| Document | Content |
|----------|---------|
| `_project_support/docs/ARCHITECTURE.md` | Encoding design, caching strategy, LC0 comparison, deep rationale |
| `_project_support/docs/DEVELOPMENT_PLAN.md` | Known bugs, implementation phases, prioritized next steps |
| `_project_support/docs/CONTRIBUTING.md` | Dev environment, tools, testing, CI/CD |
| `_project_support/AGENTS.md` | Agent working rules, verification gates, methodology |
| `docs/NUMERICAL_DECISIONS.md` | Canonical numerical-decision register; unsupported values marked |
| `tools/human_preflight/READINESS_V3.md` | Human Antichess acquisition, manifests, pool, encoding fix, and preflight verdicts |
| `tools/oracle_audit/AUDIT.md` | Watkins/proof audit and oracle value-only contract |
| `docs/RELOCATION_INVENTORY.md` | Preflight relocation, ownership, and cleanup approval list |
| `docs/LICHESS_MONTHLY_ACQUISITION_PLAN.md` | Proposed monthly-dump acquisition: sample evidence, caps, dedupe, account holdout |
| `docs/LICHESS_MONTHLY_ANALYSIS_2026-10.md` | Executed 2026-10 full-month analysis, P1 build result, and rejection waterfall |
| `docs/reports/monthly_p1_2026-10/` | Committed P1 selection/build/verification/manifest snapshots |
| `BetaChess-main/docs/PLAY_STRENGTH_DIAG.md` | S1-S5 search/value/policy diagnostics and Fairy-Stockfish ladder |
| `BetaChess-main/docs/FULL_RUN4_REPORT.md` | full4 training, evaluation, arena, and checkpoint result |
| `BetaChess-main/docs/FULL_RUN5_REPORT.md` | full5-lite B launch, probe abort, gate FAIL, and artifacts |
| `docs/SEARCH_FORCED_AUDIT.md` | forced-chain/mcts-solver audit and `forced_chain_max` context |

> Bulk datasets and checkpoints are local-only (gitignored). The documentation, tools, and small report snapshots linked above are tracked.

---

## Features

- **Pure MCTS self-play** — PUCT search (FPU, legal-move masking, batched inference, Dirichlet noise, transposition table) generates all training games. Stockfish game-generation was removed as slow/ineffective (decision R1).
- **AlphaZero-style network** — 8 residual blocks × 128 channels, SE(16), WDL value head, moves-left sigmoid head (~2.5M params; `_comment_arch` in settings.json). Active config is the small profile; architecture defaults read from settings.json via config.load_config().
- **Multi-source training data** — self-play MCTS + Lichess bot games (reserved anchor) + solved 3-piece endgames + opening book, mixed by steady-state source quotas with per-source loss weights.
- **Curriculum safety guardrails** — the curriculum now enforces full phase coverage after the curriculum start; a gap is a hard error instead of silently falling back to global source limits. This prevents the iter-61 replay-composition regression.
- **Columnar training loader** — shard data stays in typed columnar arrays instead of per-row Python boxing, with canonical source normalization (`self_play` -> `selfplay`, reserved `lichess_bot` slot) to avoid silent weighting drift.
- **Hardware-aware** — auto-detects CUDA/CPU, auto-scales dataset size from available RAM, and applies a resource calibration / preflight recipe check before expensive runs.
- **Promotion gate** — candidates must beat the baseline (55% score) with an arena carry-forward floor; endgame WDL accuracy as a regression co-filter.
- **Self-stopping POC runs** — auto-stop on gate failures, overfit, no-learn, or NaN.
- **Observability and perf monitoring** — stage timings, inference panel, pause report, and monitor output are recorded around training/self-play runs so the loop can diagnose PID exits and restoration drift.

---

## High-Level Architecture

Three layers:

```
PIPELINE     →  pipeline.py — CLI, iteration loop, dispatch, checkpoints, evaluation gate
MODEL/MCTS   → search/ (native Rust search + shared helpers) + beta_chess/ (trainer, model, loss, data_loader, curriculum)
CONFIG       →  config.py (typed dataclasses) + settings.json (values) — single source of truth
```

`config.load_config()` is the **only** settings reader. CLI overrides land in `cfg.runtime`; no module-level config globals exist anywhere.

### Data flow per iteration

```
settings.json → load_config()
  │
  ├─ 1. Apply phase config (curriculum source weights, batch quotas, fraction limits)
  ├─ 2. MCTS self-play — current best model plays games via PUCT, saves NPZ shards
  ├─ 3. Training — multi-source weighted dataset → ChessNet, early stopping, crash-resume
  └─ 4. Evaluation gate — candidate vs baseline → promote if ≥ 55% (+ carry-forward floor)
```

### Component map

| Module | Role |
|--------|------|
| `pipeline.py` | Orchestrator: CLI, iteration loop, phase config, promotion gate, POC auto-stop |
| `search/mcts.py` | Native-only search entry point; self-play game orchestration, NPZ saving |
| `search/common.py` | Shared backend-agnostic helpers: MCTS params, profiler, terminal values, temperature sampling |
| `search/native_search.py` | Native backend facade: persistent `UctSearch` handle, batched NN callback, backend resolution (native-only; retired-legacy requests fail with an actionable error) |
| `native_core/` | Rust/PyO3 crate (`betachess_native`) — board/movegen, 8×8×73 action encoding, 16-plane encode, terminal detection, UCT search, Zobrist TT |
| `evaluation/arena.py` | Candidate vs baseline match, SPRT option |
| `evaluation/benchmark.py` | Arena benchmarks between checkpoints and search baselines |
| `evaluation/promotion.py` | Promotion gate — endgame co-filter + arena/SPRT gate |
| `evaluation/endgame.py` | Solved-val shard loading + WDL accuracy |
| `evaluation/metrics.py` | Phase 4 metrics — holdout policy/value, anchor scores, value-zeroed delta |
| `data_generation/book_starts.py` | Optional position diversity via book starts |
| `data_generation/legacy.py` | Legacy self-play generation (iter0 bootstrap) |
| `data_generation/importer.py` | Multi-format importer CLI: PGN/PGN.zst/NPZ/FEN → training shards (filters, shard-size, spawn workers) |
| `data_generation/readers.py` | Streaming readers (zstd-decompressed PGN, NPZ re-shard, FEN/EPD) |
| `data_generation/writer.py` | Batched NPZ shard writer (human-games schema, uncompressed) |
| `tools/checkpoint_util.py` | Checkpoint paths + crash-resume state |
| `tools/startup.py` | Startup banner + GPU/legacy-model info |
| `tools/play.py` | Play against / self-play a model (root `play.py` CLI shim) |
| `tools/activation_analysis.py` | Neuron activation analysis (root `activation_analysis.py` CLI shim) |
| `tools/make_holdout.py` | Build the frozen holdout (moves shards out of the training pool) |
| `tools/plot_metrics.py` | Per-metric line charts from `poc_metrics.jsonl` |
| `tools/weight_symmetry.py` | Duplicate-filter / lockstep-gradient detector |
| `tools/reliability.py` | Value-head reliability diagram + Brier |
| `tools/error_slices.py` | Value error slices by source / phase / side-to-move |
| `tools/tiny_overfit.py` | Tiny-overfit sanity check (can the model fit 1-2 batches?) |
| `tools/audit.py` | Phase 4+5 audit orchestrator → `diagnostics/iterN/` |
| `beta_chess/trainer.py` | Training loop, device management, watchdog, dataset sizing |
| `beta_chess/model.py` | ChessNet — conv torso + policy/value/moves-left heads |
| `beta_chess/loss.py` | Weighted multi-head loss (policy CE + value CE + Q MSE + moves-left SmoothL1) |
| `beta_chess/data_loader.py` | NPZ shard loading, source weighting, quota batch sampler |
| `beta_chess/curriculum.py` | 4-phase data source scheduling |
| `beta_chess/checkpoint.py` | Checkpoint save/load, crash-resume |
| `beta_chess/diagnostics.py` | Activation stats (dead %, participation ratio), filter cosine-sim, channel-grad degeneracy |
| `encoding.py` | Board → 16-plane tensor; move ↔ 4672-dim action |
| `config.py` | Typed config + `RuntimeOverrides` |

Standalone tools (run as `python -m tools.<name>` or via root shims `play.py` / `benchmark.py` / `activation_analysis.py`): `play.py` (play against / watch the model), `benchmark.py` (arena strength benchmarks), `activation_analysis.py` (layer diagnostics), `tools/audit.py` (metrics + diagnostics suite), `tools/make_holdout.py` (frozen holdout), `tools/tiny_overfit.py` (sanity check).

---

## Repository Layout

```
├── pipeline.py, encoding.py                          ← engine core (slim orchestrator + encoding)
├── search/                                             ← native Rust search facade, shared self-play helpers
├── evaluation/                                       ← arena, benchmark, promotion gate, endgame, metrics
├── data_generation/                                  ← book_starts, legacy bootstrap
├── tools/                                            ← play, benchmark CLI shims, diagnostics suite
├── native_core/                                      ← Rust/PyO3 search crate (betachess_native)
├── config.py, settings.json                          ← single config source
├── beta_chess/                                       ← model, trainer, loss, data, curriculum, diagnostics
├── tests/                                            ← unittest suite
├── play.py, benchmark.py, activation_analysis.py     ← root CLI shims into tools/
├── datasets/ (incl. holdout/), model_data/           ← training data + checkpoints (local-only)
└── _project_support/                                 ← docs, AGENTS.md, old artifacts (gitignored)
```

---

## Provenance and license

BetaChess is an original implementation by the repository contributors. It is
**not** a fork of Leela Chess Zero (LC0), Stockfish, or another chess engine,
and no upstream engine source is vendored in this repository. AlphaZero-style
PUCT search and LC0-style policy/value heads are design references, cited in
`_project_support/docs/ARCHITECTURE.md`; they are not copied source.

The code and documentation are released under the MIT License; see
[`LICENSE`](LICENSE). Third-party dependencies keep their own licenses. Bulk
datasets, checkpoints, and logs are gitignored and are not redistributed here;
their upstream sources keep their own terms.

## Setup & Installation

```bash
# 1. Create virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1     # Windows
source .venv/bin/activate      # Linux/macOS

# 2. Install
pip install -e .               # runtime deps
pip install -e ".[dev]"        # + ruff, mypy, pytest, bandit
```

---

## Quick Start

The active path is human-only supervised pretraining on shards, followed by
read-only diagnostics. Start with `BetaChess-main/docs/HUMAN_ONLY_SHARD_PIPELINE.md`,
`BetaChess-main/docs/FULL_RUN4_REPORT.md`, and
`BetaChess-main/docs/FULL_RUN5_REPORT.md`.

The commands below cover the retained POC self-play loop plus evaluation and
interactive play. The POC loop is not the current pretraining run.

```bash
# POC self-play loop (legacy; not the active human-only run)
python pipeline.py

# Resume from last checkpoint (default behavior)
python pipeline.py

# Minimal output (iteration + score only) / maximal debug
python pipeline.py --quiet
python pipeline.py --debug

# Skip parts
python pipeline.py --no-mcts --no-eval   # train only on existing data
python pipeline.py --device cpu          # force CPU

# Run tests (unittest, no pytest needed)
python -m unittest discover -s tests -v

# Compare the current best human-only checkpoint against the pinned production net
python benchmark.py --ckpts model_data/full4_iter1.pth.tar \
    model_data/current_net_b8c128_iter236.pth.tar

# Interact with the current best human-only model
python play.py --ckpt model_data/full4_iter1.pth.tar --reads 400
```

> Interactive play defaults to 75 reads. `--reads 400` is the diagnostic/arena
> reference and is recommended for meaningful play.

---

## Latest Changes

| Date | Commit | Change |
|------|--------|--------|
| 2026-11-28 | `5272a0c` | Native `forced_chain_max` cap (default `64`) for the forced-chain walk, preventing loops on repeating forced moves. `forced_chain` itself stays default off. |
| 2026-11-26 | `cbeb045` | S1-S5 play-strength diagnostics and the Fairy-Stockfish fixed-node ladder. |
| 2026-11-26 | `1e43b42` | Play-strength diagnostics for search, value, policy, and the ladder proposal. |
| 2026-11-26 | `17a8628` | full5-lite B outcome, gate FAIL, and arena pool tooling. |
| 2026-11-25 | `bda7860` | Segmented full5-lite B support, replay mixture, atomic boundaries. |
| 2026-11-25 | `a303700` | full4 report and arena anchor option. |
| 2026-11-25 | `bd33cf4` | full5 proposal, full4 readiness, king-regression analysis. |

## Play-Strength Snapshot (2026-11-26)

Read-only diagnostics; no training, promotion, or pointer change. Protocol:
150 seeded openings x both colours, 400 reads unless stated, `tau=0.5` for the
first 8 plies then argmax. Details: `BetaChess-main/docs/PLAY_STRENGTH_DIAG.md`.

| Signal | Result |
|--------|--------|
| full4 MCTS 400 vs uniform-random legal mover | `98/1/1`, score `0.985`, Elo `+726.9` (`+387.5` to `+1066.4`) |
| full4 raw policy argmax vs uniform-random | `48/6/46`, score `0.510`, Elo `+6.9` (`-88.2` to `+102.1`) |
| Search ablation vs full4 MCTS 400 | policy argmax `-594.2` Elo; MCTS 100 `-405.5`; value q forced 0 `-335.4` |
| MCTS 400 vs MCTS 1600 | `35/16/249`, score `0.143`, Elo `-310.6`; 1600 is stronger |
| Value head, full4 | CE `0.901960` vs constant `0.823273`; sign accuracy `0.6388`; AUC `0.7344`; ECE(5) `0.1012` |
| Policy, full4 validation | CE `1.4255`, top-1 `0.5151`, top-5 `0.8407` |
| Fairy-Stockfish 14, full4 400 vs n1000 | `24/6/270`, score `0.0900`, Elo `-401.9` |
| Fairy-Stockfish 14, full4 1600 vs n1000 | `78/5/217`, score `0.2683`, Elo `-174.3` |

Value ranking signal exists but calibration is poor; the value head scores worse
than a constant class-frequency predictor on most ply buckets. Policy degrades
with branching and is hardest in no-capture positions. full5-lite B did not
change these conclusions: it failed its gate and remains unpromoted.

---

## Model Architecture

Active configuration (`settings.json` → `training.*`; verified against checkpoint
`model_config` by `tools/architecture_report.py`): **8 residual blocks × 128 channels,
SE(16), policy 32, value_fc 64, moves_left_fc 64, WDL value head, 4672 actions,
2,748,385 parameters** (checkpoint prefix `current_net_b8c128`).

```
Input (16, 8, 8)
  │  ConvBlock: Conv2d(16→128, 3×3) + BatchNorm + ReLU
  ▼
ResBlock ×8   ──  Conv(128→128, 3×3) → BN → ReLU
                  → Conv(128→128, 3×3) → BN → Dropout2d(0.15)
                  → SqueezeExcitation(128→16) → skip connection
  │
  ├─ Policy head: Conv(128→32) → BN → Dropout → Conv(32→73, 1×1) → softmax
  │               (8×8×73 = 4672 legal-action encoding)
  ├─ Value head:  Conv(128→32) → FC(2048→64) → FC(64→3) → softmax (Win/Draw/Loss)
  └─ Moves-left:  Conv(128→32) → FC(2048→64) → FC(64→1) → sigmoid
```

> Prior "medium" profile (12 blocks × 256 channels, SE 64, value/moves-left FC 80,
> ~16M params) is preserved only as `config.py` dataclass defaults and is **not**
> active. See the size table below.

### Board encoding: 16 planes

| Planes | Content |
|--------|---------|
| 0–5 / 6–11 | White / Black pieces (P, N, B, R, Q, K) |
| 12 | Side to move |
| 13 | Mandatory-capture flag (Antichess-specific) |
| 14 | 50-move clock (normalized) |
| 15 | En passant target square |

---

## Key Settings

All configuration lives in `settings.json` — the current values:

| Key | Value | Meaning |
|-----|-------|---------|
| `general.device` | `auto` | `auto` / `cuda` / `cpu` |
| `general.num_processes` | 4 | MCTS self-play workers |
| `general.num_iterations` | 60 | Training loop iterations |
| `general.skip_mcts_until_iter` | 0 | Self-play starts from this iteration |
| `mcts.num_games` | 300 | Self-play games per iteration |
| `mcts.num_reads` | 300 pinned | Search visits per move (`num_reads_start=300`, `num_reads_max=300`; ramp configured but inactive) |
| `mcts.game_move_limit` | 80 | Self-play fullmove cap |
| `mcts.time_budget_minutes` | 26 | Calibration-derived self-play budget in auto resource mode |
| `mcts.probability_of_subtree_reuse` | 0.25 | Subtree reuse probability |
| `mcts.backend` | native | Rust search (betachess_native) is the only backend; "legacy" requests fail loudly (retired) |
| `mcts.inference_batch_size` | 128 | Leaves per NN batch |
| `mcts.c_puct` | 1.5 | Exploration/exploitation balance |
| `mcts.fpu_reduction` | 0.2 | First-play-urgency reduction |
| `mcts.dirichlet_alpha` / `_epsilon` | 0.3 / 0.25 | Root noise shape / mixture |
| `mcts.dirichlet_alpha_decay` | 0.95 | Per-iteration noise reduction |
| `mcts.virtual_loss` | 1.0 | Parallelization penalty |
| `mcts.self_play_temperature` / `temperature_moves` | 1.0 / 12 | Exploration for first N moves |
| `mcts.eval_temperature` | 0.0 | Deterministic (argmax) evaluation |
| `mcts.selfplay_value_weight_*` | 0.30 / 0.02 / 1.0 | Value-target trust ramp |
| `training.num_residual_blocks` / `conv_channels` | 8 / 128 | Model size |
| `training.learning_rate` / `weight_decay` | 0.002 / 0.01 | AdamW |
| `training.batch_size` / `num_epochs` | 256 / 6 | Training loop |
| `training.patience` | 2 | EMA early stopping |
| `training.max_train_positions` / `max_replay_positions` | 120000 / 15000 | Train / replay caps |
| `training.lr_scheduler` / `warmup_epochs` | cosine / 5 | LR schedule |
| `training.policy/value/q/moves_left_loss_weight` | 1.5 / 0.5 / 0.25 / 0.2 | Loss blending |
| `evaluation.promotion_score` | 0.55 | Legacy point-estimate value; ignored by the SPRT decision (`promotion_mode=shadow`) |
| `evaluation.num_games` / `num_reads` | 10 / 200 | Gate match size |
| `evaluation.endgame_validation_enabled` | false | WDL regression co-filter (solved_val data has no outcome labels — disabled) |
| `evaluation.stop_after_consecutive_rejections` | 0 | POC auto-stop disabled (arena repair 2026-08-28) |
| `benchmark.enabled` / `carry_forward_floor` | false / 0.40 | Per-iteration point-estimate bench replaced by shadow SPRT; CLI bench remains callable |
| `metrics.enabled` | false | Phase 4 metrics hook per iteration (tracking-only) |

### Architecture scaling

| Scale | Blocks | Channels | SE | Params |
|-------|--------|----------|-----|--------|
| Small (default) | 8 | 128 | 16 | ~2.5M |
| Medium (prior default) | 12 | 256 | 64 | ~16M |
| Large | 20 | 320 | 64 | ~40M |
| Tiny (proven Phase 8: 4-iter pipeline proof) | 4 | 48 | 12 | ~332k |

---

## Metrics & Diagnostics (Phases 4-5)

Tracking-only metrics system (no gate interaction) plus a diagnostics suite.
All of it runs on the frozen holdout: 10k lichess + ~5.7k self-play rows
physically moved out of the training pool into `datasets/holdout/`
(`tools/make_holdout.py`).

- **Per-iteration metrics** (`metrics.enabled: true` in settings): policy
  CE/top-1 and value Brier/corr/sign-acc on the holdout, the value-zeroed
  delta (candidate vs its value-zeroed twin), and quick anchor scores
  (`score_vs_best5/20` from `model_data/anchors.json`).
- **Session-end / manual SPRT** (`tools/audit.py --sprt`): SPRT vs the
  previous-best anchor at reads 200 — reads-50 arenas are all-draws and SPRT
  LLR cannot move, so decisive-games SPRT only runs at session end.
- **Charts**: `tools/plot_metrics.py` — one figure per metric
  (`diagnostics/metrics/`), judged independently, no composite.
- **Diagnostics suite** (`python -m tools.audit --iter N` →
  `diagnostics/iterN/`): weight-symmetry/duplicate-neuron detector,
  gradient-degeneracy, reliability diagram + Brier, error slices by
  source/phase/side-to-move, and the tiny-overfit sanity check.
  Captum policy-conductance is deferred (tracked).
- **Observed so far**: the value head is weakly calibrated (Brier ~0.93-1.04,
  sign-acc ~0.48 ≈ chance) across both b8c128 (iter13/16/20) and the b4c48
  proof run; `policy_conv2` carries 20-22/73 zero-gradient channels (12/73 on
  b4c48) with near-1.0 pairwise correlation; endgame-slice value Brier
  improves across iterations. The b4c48 tiny proof (Phase 8) ran 4 iterations
  crash-free on native with 12 self-play shards/iter and clean metrics rows.

---

## Design Choices & Rationale

Each row is an explicit choice. `0` = no documented rationale (empirically tuned / standard default).

| Choice | Value | Rationale |
|--------|-------|-----------|
| **Pure MCTS self-play** (no Stockfish game-gen) | — | SF generation was too slow and ineffective as training signal (decision R1); MCTS self-play carries the loop |
| **16-plane input** vs AlphaZero's 119 | 16 | Antichess has no castling and mandatory captures suppress repetition — the missing planes aren't needed (ARCHITECTURE.md) |
| **Mandatory-capture plane** | plane 13 | Capture-forcing is the defining Antichess rule; encoding it directly shapes the whole game |
| **4672-action policy** (8×8×73) | — | Legal-move masking over the full action set; compact for Antichess's move space |
| **12 blocks / 256 channels** | 8 blocks / 128 channels / ~2.5M params | Active POC profile from settings.json (`_comment_arch`); single-GPU compute budget (ARCHITECTURE.md) |
| **SE bottleneck** | 16 | 4:1 ratio with 128 conv channels; active from settings.json |
| **WDL value head** | 3-way softmax | LC0-style; smoother targets than scalar win prob |
| **Moves-left head** | sigmoid | Auxiliary target for game-length awareness |
| **Policy:Value loss 3:1** | 1.5 : 0.5 | Policy generalizes across data sources; value targets are source-dependent and noisy |
| **Q vs Z blend** | 0.25 | Blend search-q with game-outcome targets |
| **Self-play value trust ramp** | 0.30 → 1.0 | As the model improves, its own MCTS evaluations become more trustworthy |
| **c_puct** | 1.5 | 0 (standard AlphaZero value) |
| **FPU reduction** | 0.2 | 0 |
| **Dirichlet noise** | 0.3 / 0.25 / 0.95 | 0 (standard AlphaZero values + decay) |
| **Virtual loss** | 1.0 | 0 (standard parallel-search value) |
| **Promotion gate 0.55** | — | Without a gate, one overfit iteration replaces a good model (measured 0–60 collapse) |
| **Carry-forward floor 0.45** | — | Candidate below floor → baseline copied forward; required, not optional |
| **Endgame validation co-filter** | −0.05 reject | Detects value-head regression on solved 3-piece endgames |
| **POC auto-stop** | — | Stop grinding iterations on gate failure / overfit / no-learn / NaN |
| **Source mixing** | Steady-state: selfplay dominant (lichess_bot: 0.00–0.05 reserved; book/solved: 0.00–0.10); expert data no longer bootstraps (decision R1 removed Stockfish/Lichess-hoarding) |
| **`--quiet` / `--debug` logging** | — | Minimal output for runs, maximal for debugging; fallbacks always logged |
| **Learning rate / WD / warmup / patience / epochs** | 0.002 / 0.01 / 5 / 2 / 6 | UTD-repair (2026-08-29): patience 2 + 6 epochs fixes policy collapse from 24-epoch overfitting on 85-90% overlapping window |

---

## Training Behaviors

| Behavior | Self-Play | Evaluation |
|----------|----------|------------|
| Dirichlet noise at root | Enabled | Disabled |
| Dirichlet alpha | 0.3 × 0.95^iteration | N/A |
| Move temperature | 1.0 (first 12 moves) | 0.0 (argmax) |
| Virtual loss | 1.0 | N/A |
| Subtree reuse | 25% | N/A |

---

## Training Methodology Notes

Practical findings, in order of importance:

1. **Measure strength, not just loss.** Val loss plateaued while actual strength changed a lot. The arena (`benchmark.py`, gated by `benchmark.enabled`) is the real signal — read `bench_score` in `poc_metrics.jsonl`.

2. **Without a promotion gate, quality collapses.** A single overfit iteration can regress a good model (measured: parity → 0–60 sweep). `benchmark.carry_forward_floor` prevents this — treat it as required.

3. **The value head needs search-useful targets, not noisy outcomes.** Lichess outcomes are blunder-decided; calibration stays ≈ chance. Deeper self-play reads (`mcts.num_reads` 200+) produce search-useful q-targets — after that the model beat its value-zeroed twin 22–0. Judge the value head by the value-zeroed benchmark delta, not outcome accuracy.

4. **LC0-style training: right principle, but not "6 epochs × 60 iterations".** Continuous small steps over a rolling buffer of fresh self-play is the right anti-overfit model, but 100 full self-play iterations is a compute wall on low VRAM. Middle ground: **6 epochs/iteration** (UTD-repair, settings.json), ~30–50 iterations, replay capped to recent ~3–5 iterations, keep the carry-forward gate.

5. **Diagnostics.** `activation_analysis.py` renders dead %, participation ratio, weight/gradient norms, and value calibration into `diagnostics/`. Enable `diagnostics.log_activations` for per-epoch TensorBoard stats. Observed: healthy torso, collapsed SE bottleneck (participation ~2–7 of 16) — watch when scaling.

---

## References

- LC0 repo: https://github.com/LeelaChessZero/lc0
- LC0 architecture: https://lczero.org/dev/lc0/architecture/
- LC0 search: https://lczero.org/dev/lc0/search/alphazero/
- Lichess database: https://database.lichess.org/

