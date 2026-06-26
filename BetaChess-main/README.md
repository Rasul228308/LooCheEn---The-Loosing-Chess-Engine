# BetaChess

BetaChess is a small AlphaZero-style Antichess engine written in Python/PyTorch. It is not Leela Chess Zero (LC0), does not use LC0 weights, and should not be expected to approach LC0 strength without a much larger training system. LC0 is used here as the engineering reference point for what a strong neural-MCTS chess engine looks like.

LC0's current strongest networks and search stack are more advanced than this repo. In particular, LC0 documentation notes that LC0 moved beyond the older ResNet-only era toward transformer-based architectures. This repo intentionally implements the smaller LC0/AlphaZero ideas that matter most for correctness and local iteration: legal move masking, WDL values, PUCT/FPU search, batched inference, and side-to-move training targets.

Primary LC0 references used for this repo update:

- LC0 engine repository: <https://github.com/LeelaChessZero/lc0>
- LC0 AlphaZero/PUCT primer: <https://lczero.org/dev/lc0/search/alphazero/>
- LC0 neural-network topology notes: <https://lczero.org/dev/backend/nn/>
- LC0 public training server: <https://training.lczero.org/>

## What Changed

The repo has been moved closer to LC0/AlphaZero practice while staying practical for local Antichess experiments:

- Board input is now side-to-move aware: `encoding.py` uses 16 planes instead of 14, adding turn and en-passant context.
- The model now uses residual blocks with optional Squeeze-and-Excitation, a convolutional policy head, and a Win/Draw/Loss value head.
- Search converts WDL to scalar Q with `Q = W - L`, following the LC0 convention described in the LC0 primer.
- MCTS now masks illegal moves and renormalizes legal priors before search.
- PUCT now uses First Play Urgency (FPU) instead of the old parent-Q initialization toggle.
- Batched search now uses unscored virtual visits instead of permanently applying virtual loss to Q.
- MCTS nodes store compact per-legal-move edge arrays instead of three full 4672-entry arrays per node.
- Self-play values are stored from the side-to-move perspective, not from White's perspective for every position.
- Root advancement now follows the actually played board when subtree reuse is disabled.
- Checkpoint loading is compatibility checked, so stale 14-plane checkpoints do not silently crash later.
- Phase 1 correctness work now separates self-play and evaluation search behavior, preserves the best validation checkpoint, avoids duplicating the current iteration as replay data, fixes iteration-count semantics, refreshes arena model discovery, pins dependency ranges, and adds smoke tests.
- Phase 2/3 data hygiene work now normalizes old and new dataset rows into source-aware weighted samples, logs source mix and policy/value loss parts, writes self-play rows with explicit source metadata, and adds a throughput benchmark script.
- Phase 4 ingestion work now loads preprocessed external shards, enforces dataset-level source fraction limits, and adds a strict offline Lichess Antichess PGN importer.
- Phase 6 evaluation-gate work now evaluates trained candidates against the current checkpoint before promotion when enabled.
- Phase 7 profiling work now measures MCTS phase timings before any C++/lower-level rewrite.
- Phase 7 optimization work now deduplicates pending batched leaves and caches per-node terminal values.

## Phase 1 Milestone

The first implementation milestone from `DEVELOPMENT_PLAN.md` is complete. This milestone focused on correctness and reproducibility before adding larger data sources or lower-level rewrites.

Implemented:

- `MCTS.UCT_search()` now accepts `search_mode="selfplay"`, `"eval"`, or `"analysis"`.
- Root Dirichlet noise remains enabled for self-play by default, but is disabled automatically in `eval` and `analysis` modes.
- `arena.py` uses evaluation search, so model-vs-model games are not polluted by self-play exploration noise.
- `train()` now saves and reloads the best validation checkpoint for the next iteration instead of letting the final epoch silently overwrite it.
- Replay loading now uses only previous iterations; the current iteration dataset is no longer loaded twice.
- `pipeline.py` now treats `general.num_iterations` as the exact number of iterations, not an inclusive final index.
- `arena.py` merges newly discovered checkpoint files into `model_stats.txt` state.
- `requirements.txt` now uses bounded dependency ranges.
- `tests/test_core.py` covers move encode/decode roundtrips, terminal value perspective, and evaluation-mode root-prior behavior.

Still not implemented after Phase 1:

- Lichess PGN preprocessing.
- Opening-book start positions.
- Candidate-vs-best promotion gate.
- Lower-level MCTS/movegen rewrite.

The next major work should start with data mixing and source weighting. That is the point where the design needs more careful choices about Lichess noise, solved/opening labels, and batch composition.

## Phase 2/3 Milestone

The second completed milestone covers measurement and the first data-mixing layer. The repo can now accept future self-play, solved, book, and Lichess-style samples without treating every row as equally trustworthy.

Implemented:

- `beta_chess._coerce_dataset_rows()` accepts old rows shaped as `[state, policy, value]`.
- It also accepts extended rows shaped as `[state, policy_or_move, value, source, weight]`.
- Dict rows are supported with keys such as `state`, `policy`, `move_index`, `value`, `source`, `policy_weight`, and `value_weight`.
- A scalar move index is expanded into a one-hot `4672` policy vector during loading.
- Every compatible row is normalized internally to `[state, policy, value, policy_weight, value_weight, source]`.
- `ChessLoss` applies separate per-sample policy and value weights.
- Policy and value loss components are logged separately during training.
- Training logs source counts and summed source weights for the current iteration, replay, train split, and validation split.
- New self-play shards are saved with source metadata: `[state, policy, value, "selfplay", 1.0]`.
- `settings.json` now has a `data` section for source defaults.
- `benchmark.py` measures batched inference positions/second and MCTS reads/second.
- Tests now cover weighted dict rows and zero-weight value loss behavior.

Current supported sources and default weights:

| Source | Policy weight | Value weight | Intended use |
| --- | ---: | ---: | --- |
| `selfplay` | `1.0` | `1.0` | Main MCTS training data |
| `solved` | `1.0` | `1.0` | Trusted solved/tablebase labels |
| `book` | `0.2` | `0.0` | Low-weight opening policy hints |
| `lichess` | `0.15` | `0.0` | Noisy human policy warm start |
| `unknown` | `1.0` | `1.0` | Backward-compatible fallback |

The source-weight system is intentionally conservative: Lichess and book samples can shape policy early, but they do not push value unless explicitly configured.

Still not implemented:

- Book-start self-play.
- C++/Rust movegen or MCTS acceleration.

## Phase 4 Milestone

The third completed milestone makes external data ingestion possible without parsing raw PGN inside the training loop.

Implemented:

- `beta_chess.load_external_training_rows()` scans configured external data directories.
- Supported external shard formats are `.npz`, `.pkl`, and `.pickle`.
- `.npz` shards can store either full `policies` or compact scalar `moves` / `move_indices`.
- Legacy pickle rows from external directories inherit the directory source, so old `[state, policy, value]` rows loaded from `datasets/human_antichess` become `lichess` rows instead of accidental `selfplay`.
- Dataset-level source fraction caps are applied before train/validation splitting.
- Default caps are 20% `lichess`, 10% `book`, and 10% `solved`.
- `human_import.py` converts filtered Lichess Antichess PGNs into compressed `.npz` shards.
- The importer supports plain `.pgn`, `.pgn.gz`, and `.pgn.zst`.
- The importer filters by variant, result, rating, rated-event status, abnormal termination, rough time-control length, and minimum ply count.
- Lichess rows are policy-only by default: `policy_weight=0.15`, `value_weight=0.0`.
- Tests cover `.npz` shard loading, fallback source assignment for legacy pickle shards, source fraction limiting, and importer game filtering/encoding.

Example Lichess import:

```bash
python human_import.py lichess_db_antichess_rated_2026-01.pgn.zst --output-dir datasets/human_antichess --min-rating 2200 --max-games 10000
```

The importer is intentionally strict. Loosen filters only after checking that the produced rows improve evaluation results.

## Phase 6 Milestone

The fourth completed milestone adds promotion safety. Training can now reject a newly trained checkpoint if it does not beat the current checkpoint in deterministic evaluation.

Implemented:

- `evaluation.py` provides deterministic Antichess eval games with `search_mode="eval"`.
- Candidate and baseline models alternate colors during evaluation.
- Candidate score is computed from the candidate perspective: win `1.0`, draw `0.5`, loss `0.0`.
- `promotion_passed()` accepts candidates only when the score rate reaches `evaluation.promotion_score`.
- `pipeline.py` can run the promotion gate after training.
- When the candidate passes, `iterN+1` remains the trained checkpoint.
- When the candidate fails, `pipeline.py` copies the baseline checkpoint forward to `iterN+1`, so the next self-play iteration continues from the last accepted model.
- Promotion decisions are appended to `promotion_history.jsonl`.
- `arena.py` now reuses the same deterministic eval game implementation.
- Tests cover candidate score calculation and promotion threshold behavior.

Promotion gate settings:

```json
{
  "evaluation": {
    "enabled": false,
    "num_games": 20,
    "num_reads": 128,
    "max_fullmoves": 120,
    "promotion_score": 0.55,
    "promotion_log": "promotion_history.jsonl"
  }
}
```

The gate is disabled by default because it can be expensive. Enable it before trusting large Lichess/book mixtures or longer training runs.

## Phase 7 Profiling

The fifth completed milestone adds profiling needed before any lower-level rewrite. The goal is to measure real bottlenecks instead of guessing.

Implemented:

- `MCTS.MCTSProfiler` records per-phase time and call counts.
- Timed MCTS phases include root copy, leaf selection, child board copy/push, terminal checks, legal action expansion, prior normalization, board encoding, tensor creation, neural inference, output conversion, backup, and final best-move selection.
- `benchmark.py --profile-mcts` prints a phase breakdown sorted by total time.
- Profiling is opt-in. Normal training and self-play do not allocate or print profiler data.
- Tests verify that the profiler records expected MCTS phases.
- Batched MCTS now evaluates each pending leaf once per batch, even if selection reached the same leaf repeatedly.
- Duplicate pending selections still receive value backups, preserving the existing virtual-visit accounting while avoiding redundant neural input rows.
- Each node now caches its terminal value because a node's board is immutable after creation.
- The profiler reports requested leaf evaluations, actual network leaf evaluations, and deduplicated pending leaves.

Run a profiled MCTS benchmark:

```bash
python benchmark.py --positions 32 --inference-repeats 8 --reads 128 --searches 8 --profile-mcts
```

Use a realistic read count before making rewrite decisions. Very small searches can make neural inference look artificially dominant because the Python tree has not grown much yet.

On a local CPU smoke benchmark with `--positions 8 --inference-repeats 2 --reads 64 --searches 2 --profile-mcts`, pending-leaf deduplication and terminal caching improved measured MCTS reads/sec from roughly `653` to roughly `1765`. Treat that as a local sanity check, not a universal speed claim.

Rewrite decision rule:

- If `network_inference` dominates, improve batching, GPU/backend use, or ONNX/TensorRT before rewriting movegen.
- If `child_copy_push`, `select_leaf`, `expand_legal_actions`, or `batch_encode` dominate at realistic reads, move that area to C++/Rust first.
- Do not rewrite PyTorch training first unless profiling shows training-side Python overhead dominates. The model math already runs in optimized kernels.

## LC0 vs Adapting LC0 vs This Repo

| Path | Best use | Performance expectation | Training/resource expectation |
| --- | --- | --- | --- |
| Use LC0 directly | Standard chess engine play and analysis | Strongest practical option here. LC0 is a C++ UCI engine with GPU and CPU backends and public trained networks. | No training required if you use published LC0 nets. You need LC0 plus a downloaded network and suitable backend such as CUDA/cuDNN, ONNX Runtime, Metal, OpenBLAS, or DNNL. |
| Adapt LC0 for Antichess/variants | Serious variant engine with maximum long-term ceiling | Highest potential, because you keep LC0's optimized C++ search, batching, backend support, and training ecosystem design. It is also the hardest path. | Requires variant rule integration, legal move masking, policy mapping, input format, terminal scoring, self-play client support, and a fresh Antichess training run. Standard chess nets are not a drop-in solution for Antichess. Expect millions to billions of self-play positions for meaningful strength. |
| Use this repo | Research prototype, rule experiments, learning the pipeline | Much weaker and slower than LC0. Useful for Antichess experimentation because it is small, readable Python and uses `python-chess` variants. | Runs locally with PyTorch. Current defaults are intentionally small: 16 self-play games per worker per iteration, 128 reads/move, 6 residual blocks, 128 channels. With 6 workers that is up to 96 games/iteration. This is for iteration speed, not competitive strength. |

As of 2026-05-10, the public LC0 training server reports about 203k games played in the last day by active users, and its all-time contribution table contains individual contributors with tens or hundreds of millions of games. That scale is the main difference between a working AlphaZero-style prototype and a strong trained engine.

## Architecture

`encoding.py`

- Encodes Antichess boards as `8 x 8 x 16` tensors.
- Uses the AlphaZero-style `8 x 8 x 73` move representation, for `4672` possible encoded actions.
- Keeps this larger action space instead of LC0's compact current chess policy vector because it is simpler to adapt to variants.

`beta_chess.py`

- Defines `ChessNet`.
- Uses a residual tower with configurable depth/width.
- Adds Squeeze-and-Excitation blocks by default (`se_channels = 32`), following LC0's published residual-network topology notes rather than LC0's newest transformer direction.
- Uses a convolutional policy head over `8 x 8 x 73`.
- Uses a WDL value head and trains with cross entropy.

`MCTS.py`

- Runs PUCT search with legal-policy masking.
- Uses Dirichlet noise at the root during self-play.
- Uses FPU for unvisited moves.
- Supports batched neural-network inference.
- Stores priors, visits, and values only for legal child moves. The full 4672-vector policy is created only when saving a training target.
- Produces side-to-move value targets for training.

`pipeline.py`

- Runs the self-play/training loop.
- Creates compatible initial checkpoints when needed.
- Saves progress in `training_checkpoint.json`.

`arena.py`

- Plays Antichess model-vs-model matches and updates a simple Elo-like score file.

## Installation

```bash
pip install -r requirements.txt
```

The project uses:

- `python-chess`
- `torch`
- `numpy`
- `matplotlib`

## Running

Create or refresh the initial checkpoint:

```bash
python -c "from beta_chess import create_beta_net; create_beta_net()"
```

Run self-play plus training:

```bash
python pipeline.py
```

Run model-vs-model evaluation:

```bash
python arena.py
```

Run the smoke tests:

```bash
python -m unittest discover -s tests
```

Run syntax checks:

```bash
python -m py_compile encoding.py beta_chess.py MCTS.py pipeline.py arena.py benchmark.py human_import.py evaluation.py tests/test_core.py
```

Run a small benchmark:

```bash
python benchmark.py --positions 32 --inference-repeats 8 --reads 16 --searches 4
```

Run a profiled MCTS benchmark:

```bash
python benchmark.py --positions 32 --inference-repeats 8 --reads 128 --searches 8 --profile-mcts
```

## Settings

The current `settings.json` profile is a local development profile. It borrows LC0-shaped ideas but keeps the scale small enough to run on a normal workstation.

Important knobs:

- `mcts.num_reads`: search visits per move. Higher is stronger and slower.
- `mcts.mode`: default search mode for direct MCTS calls. Use `selfplay`, `eval`, or `analysis`.
- `mcts.add_root_noise`: enables root Dirichlet noise when the active mode allows it.
- `mcts.num_games`: self-play games per worker per iteration.
- `mcts.inference_batch_size`: larger batches improve GPU use but can increase latency.
- `mcts.c_puct`: exploration/exploitation balance.
- `mcts.fpu_reduction`: penalty for unvisited lower-prior moves.
- `training.num_residual_blocks` and `training.conv_channels`: model scale.
- `training.input_channels`: must match `encoding.INPUT_CHANNELS`.
- `training.max_current_iteration_positions`, `training.max_replay_positions`, and `training.max_train_positions`: memory guards for local runs.
- `data.selfplay_policy_weight` and `data.selfplay_value_weight`: default weights for self-play rows.
- `data.solved_policy_weight` and `data.solved_value_weight`: default weights for trusted solved rows.
- `data.book_policy_weight` and `data.book_value_weight`: default weights for opening-book rows.
- `data.lichess_policy_weight` and `data.lichess_value_weight`: default weights for human-game rows.
- `data.human_data_dir`, `data.book_data_dir`, and `data.solved_data_dir`: external shard directories.
- `data.max_external_positions`: memory guard for external shards.
- `data.max_lichess_fraction`, `data.max_book_fraction`, and `data.max_solved_fraction`: dataset-level source caps.
- `evaluation.enabled`: turns candidate-vs-current promotion gating on or off.
- `evaluation.num_games`: number of deterministic candidate evaluation games.
- `evaluation.num_reads`: MCTS reads per eval move.
- `evaluation.promotion_score`: minimum candidate score rate needed for promotion.

For a stronger Antichess run, increase in this order: self-play volume, reads per move, model width/depth, then training duration. Scaling the model before generating enough self-play data usually just overfits a weak replay buffer.

## Opening Books And Lichess Data

Opening books and Lichess games should not be treated as permanent truth.

Antichess is weakly solved as a White win beginning with `1.e3`, so book data can accelerate convergence but can also make the model memorize narrow lines. Use book starts probabilistically, only for a small number of plies, and decay their usage over training. Solved labels can receive high value weight only when the source is genuinely solved; unsolved book recommendations should be low-weight policy hints.

Lichess Antichess games are useful for supervised policy warm-starting, but they are noisy. The intended approach is to preprocess PGNs once into compact shards, filter by variant/rating/time/result quality, and then mix those samples into training with low weights. Self-play MCTS data should dominate the main training loop after warm start.

Default source weighting:

- Self-play policy/value: `1.0`.
- Solved value labels: `1.0` when genuinely solved.
- Book policy-only labels: `0.2` by default.
- Lichess policy labels: `0.15` by default.
- Lichess value labels: `0.0` by default until validated.

Planned main-training mix:

- 70-90% self-play.
- 5-20% Lichess.
- 0-10% book/solved data.

Raw PGN parsing does not happen inside normal training iterations. Convert human/book data into normalized rows or compact shards first.

## Current Wall

The repo is now past the correctness, data-hygiene, external-ingestion, promotion-gate, profiling, and first Python-side MCTS optimization milestones. The next engineering wall is inference/backend efficiency: after deduplication and terminal caching, local profiling shows neural inference as the dominant phase again.

For lower-level acceleration, do not start by rewriting move generation unless a real profile shows it dominates. If `network_inference` stays dominant at realistic settings, next investigate stronger batching, GPU use, ONNX Runtime, or a smaller/faster inference network before C++ movegen.

## Practical Recommendation

If the goal is strongest standard chess play, use LC0 directly.

If the goal is a high-ceiling Antichess engine, port the variant into LC0's C++ engine/training stack and retrain from scratch. That is a real engine project, not a README/config tweak.

If the goal is to understand and iterate on Antichess neural-MCTS ideas locally, use this repo. It now follows the parts of LC0 that matter most for correctness at this scale: side-to-move state, legal prior masking, WDL value learning, FPU, batched inference, and side-to-move value targets.
