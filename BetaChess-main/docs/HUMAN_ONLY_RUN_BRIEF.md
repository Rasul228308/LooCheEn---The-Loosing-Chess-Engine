# Human-only supervised run — guide briefing

Date: 2026-11-20. Scope: unblock and start a human-only training run from the
iter235 weights. No long run starts until the guide approves the proposed
iteration size and run plan.

## 1. Project abstract

The pipeline is a deep reinforcement-learning chess (Antichess) trainer. It
learns a policy over 4672 moves, a win/draw/loss value head, and a
moves-left head. Data flows through four stages:

1. **Acquire** — bounded Lichess downloads (API set + monthly dumps).
2. **Prepare** — PGN -> row descriptors (`fen`, `move_uci`, `wdl_stm`, weights).
3. **Train** — supervised policy/value fitting in `beta_chess/trainer.py`.
4. **Self-play / eval** — native MCTS in `native_core/`, evaluation gates.

Idle now: no training loop is authorized or running; the oracle value-only
path is disabled (unresolved book proofs are never exact labels); self-play is
out of scope for this run.

## 2. Architecture and encoding

- `beta_chess/model.py` — `ChessNet`, returns policy log-probabilities (4672),
  value softmax (3: win/draw/loss), moves-left sigmoid. Any consumer must use
  `exp(logp)` for probabilities; do not apply `log_softmax` again.
- `encoding.py` — board 8x8x16 channels; actions 8x8x73 = 4672.
- **King-promotion change (approved)**: pawn promotion to king now uses the
  otherwise-illegal pawn knight planes 56/57/58 (straight/capture-left/
  capture-right); queen keeps its normal plane. Action space stays 4672;
  checkpoint shape unchanged. Prior alias (K under Q) traced to commit
  `ed6b2db`. Diff record: `docs/KING_PROMOTION_DIFF.patch`.
- Checkpoint `model_data/current_net_b8c128_iter235.pth.tar`, sha256
  `b20d78c14799cdb31a1bf33831d4823603985d7f9ef64abae65d8c4738a49d88`. It is a
  **b8c128** net (8 residual blocks, 128 conv channels), **not** the `config.py`
  b12c256 default. Any new checkpoint must carry an encoding-version tag and
  reject mismatches (Phase B item).

## 3. Targets and losses

- `beta_chess/loss.py` `ChessLoss`: policy CE on the sparse support
  (gather-before-log), value CE vs one-hot WDL from side-to-move.
- Human contract (from the register): legal-masked policy CE; source-normalized
  value CE; weights `policy_loss_weight=1.5`, `value_loss_weight=0.5`,
  `lambda_h=0.035`. The current `ChessLoss` is **not** legal-masked — Phase B
  wires a legal mask behind a flag.

## 4. Datasets

API v2 (`datasets/human_antichess_preflight/prepared/`):

- train 19,474 games / 983,132 rows; validation 3,372 / 171,122; clean train
  977,527 rows; unseen-state validation 122,729 rows / 3,293 games.

Monthly P1 (2026-10, `prepared/monthly_p1_2026-10_optionB/`):

- selected 99,969 games; built 99,887 games / 4,964,230 rows (82 zero-ply
  games dropped). Splits: train 77,676 / 3,866,847; validation 13,549 /
  680,951; account_validation 8,540 / 410,311; both_heldout 122 / 6,121.
- train sha256 `1936376385e5d85a9244587ae4ce23053a2e5191a699ba363d56bc71999439db`;
  validation `f4590b0e885d9b6279ef0d7a9639255ee5bf42bee454fc649e9a5dbd63b26007`;
  account_validation `42eacca6ec358ad361ee8a153ec5802b15a4cc5f3211d61d473e2de29d255248`;
  both_heldout `8da194bb4a78d022818b4541dfee8dca56a0b091200c7bebd01d7b4b871c8e2c`.
- 160 frozen-eval keys removed from train (24,627 rows).

Holdouts: game-level 85/15 (salt `monthly-p1-game-split-v1-20261120`); account
holdout 5% (salt `heldout-account-v2-20261120`, bucket `sha256(salt+':'+casefold(account))[:8] % 20 == 0`);
precedence `X_api > V2_both > V1_one > T_train`. API set is a separate
account-held-out check and does not join training.

Manifests: `docs/reports/monthly_p1_2026-10/` (committed snapshots) and the
ignored full selections under `datasets/`.

Oracle fixtures: `datasets/oracle_fixtures/` — e3c6 86-byte proof; g3
prototype unresolved; oracle training disabled.

## 5. Numerical-decision register

`docs/NUMERICAL_DECISIONS.md` is canonical. Every consequential number is
listed with status (`proposed`/`implemented`/`executed`) and approval state;
almost none carry explicit approval. Key values: min average rating 1500;
speed boundaries 29/179/479/1499; admit bullet/blitz; per-game cap 120;
rating_factor 0.25/0.50/0.75/1.00; speed_factor 0.70/1.00; length_factor
0.40/1.10/1.00; outcome_reliability 1.0/0.5; lambda_h 0.035; batch_size 256;
learning_rate default 0.002 (human adaptation proposed 3e-4); seed 235; P1/P2/P3
caps 100k/250k/600k games. New Phase B numbers (pool size = 2,748,385 = param
count, warmup length, iteration size, iterations, tripwire thresholds) are
registered as **proposed** until approved.

## 6. Training loop as implemented

- `beta_chess/trainer.py::train(net,dataset,iteration,cfg)`; 85/15 split;
  AdamW; cosine schedule = linear warmup (factor 0.001) + cosine anneal to
  `1e-5`, or StepLR; AMP GradScaler on CUDA; checkpoints every 4 epochs.
- `beta_chess/checkpoint.py` saves only `{model_state_dict, model_config}` in
  normal checkpoints; crash checkpoints add optimizer/scheduler/scaler state,
  epoch, counters, loss lists. Identity is by content hash, not filename.
- Iter235 checkpoint holds **no** optimizer/step/RNG state; the human run
  starts a fresh optimizer at step 0 from iter235 weights.
- Historical throughput: self-play documented in
  `REPORTS/selfplay_throughput/REPORT.md` (CUDA ~27.5 plies/s vs CPU ~25 plies/s
  at 2 threads; not training throughput). Training-step throughput for the
  b8c128 net is unmeasured; Phase B measures it over 50 steps.
- Known fixed bottlenecks: CUDA device chosen by availability policy; Rust
  search on CPU; checkpoints are model-only (resume of optimizer requires a
  crash checkpoint); the `config.py` b12c256 defaults mismatch the b8c128
  checkpoint and must not be used to build the human net.

## 7. Diagnostics tooling and gaps

`tools/diagnostics_orchestrator.py` (concurrent, untracked) provides a versioned
measurement registry and reporters. Live policy telemetry is now wired:
`trainer.py` prints epoch-mean all-rows and decision-only legal-masked CE and
emits both in the iteration JSON. Remaining gaps: device-violation and
update-evidence checks; actual weighted-loss reduction requires a training
step. See `docs/diagnostics_orchestrator_gaps.md`.

## 8. Git state

Committed to `origin/main` (5 commits `0b0b5d7..75c6159`): encoding fix,
watkins promotion map, human-preflight tooling, oracle audit, monthly docs.
Dirty files are only concurrent work (do not touch): `config.py`,
`tools/README.md`, `tools/diagnostics_orchestrator.py`,
`docs/diagnostics_orchestrator_gaps.md`,
`tests/test_diagnostics_orchestrator_{measurement,reporter}.py`, root
`git_history.txt`.

Open decisions awaiting the guide: P2/P3 caps (proposed); iteration size and
number of iterations for the human run (proposed in Phase B); warmup length;
deletion of three external scratch directories and three zero-byte shell
artifacts (still pending approval).

## 9. Data path update (2026-11-21)

The in-RAM full-corpus loader caused a 31.6 GB OOM. The human data path now
uses compact uint8 memmap shards and a sliding-window pool:
`docs/HUMAN_ONLY_SHARD_PIPELINE.md` (storage, build, open, multiprocessing,
guards). Peak RSS is now ~0.4-1 GB instead of ~16 GB. A preflight refuses to
start when estimated peak exceeds 0.80 of MemAvailable, and a watchdog halts
cleanly below 2.0 GB available. Memory policy and the proposed `.wslconfig`:
`docs/HUMAN_ONLY_MEMORY_POLICY.md`. Logs, drivers, and caches live under the
project directory (`BetaChess-main/logs/`, `BetaChess-main/build_shards_p1.py`,
`datasets/.../train_shards_u8/`), not `/tmp`.

## 10. Decision-only reporting (2026-11-21)

Definition is fixed, not a tunable: `legal_count` from the stored legal mask;
forced means `legal_count <= 1`; top-k counts a row only when
`legal_count > k`. Shared helper: `beta_chess/metrics.py::legal_count`.

Decision-only figures are now primary in `reports/C_accuracy.md`; all-rows
figures remain labelled. Validation decision-only CE/top1/top5:
iter235 2.4215/0.3601/0.6922; iter1 1.6329/0.4487/0.7735; iter2
1.5840/0.4645/0.7892; iter3 1.5588/0.4729/0.7972. Buckets, very-common
positions (>20 repeats of `raw_board_key`), and 500-resample game-cluster 95%
CIs are in the same report. Oracle decision-only proven top1/top5 (baseline
0.2549/0.3233): iter235 0.3128/0.3877 through iter3 0.4277/0.4889.
Bootstrap and common-threshold values are registered as **proposed**.
