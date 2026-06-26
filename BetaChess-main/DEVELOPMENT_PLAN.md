# BetaChess Development Plan

This document is the working guideline for future repo edits. It combines the LC0 comparison, local architecture review, lower-level rewrite assessment, known limitations, expected outputs, and the proposed opening-book/Lichess data strategy.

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

1. Root Dirichlet noise is applied whenever the root expands, including arena/evaluation search. Evaluation should disable noise.
2. `train()` saves the best validation checkpoint, but `pipeline.py` later saves the final epoch weights over the same target path. Preserve the best model instead.
3. Current iteration data is passed into `train()`, then `load_some_previous_games(iteration)` can reload the same iteration, duplicating samples.
4. `range(start_iteration, NUM_ITERATIONS + 1)` runs one more iteration than the setting name implies.
5. Batched MCTS can evaluate the same unexpanded leaf multiple times in one batch. Add pending-leaf handling or real virtual loss.
6. MCTS uses frequent `copy.deepcopy(board)`, which is likely a major bottleneck.
7. `arena.py` does not discover newly added model files after `model_stats.txt` exists.
8. Requirements are unpinned, so environments are not reproducible.
9. Training has no source-aware sample weighting or source quotas.
10. There is no proper promotion gate that accepts a new checkpoint only if it beats the old one.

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

## Immediate Next Edits

The next practical coding pass should do the following, in order:

1. Add optional book-start support with decay.
2. Save full PGNs or compact move logs for promotion-gate games.
3. Investigate inference/backend speed if `network_inference` remains dominant.
4. Add per-batch source quotas if dataset-level caps are not enough.
5. Optimize the measured bottleneck before any broad C++ rewrite.

Do not start with a full lower-level rewrite. The repo needs correctness, evaluation, and data hygiene first.
