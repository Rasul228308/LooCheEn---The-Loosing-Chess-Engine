# Supervised Preflight from iter235 — Readiness V2

Date: 2026-11-01
Training approval: **NO**
Acquisition authorization: bounded Lichess download and preparation only

Verdicts:

```text
HUMAN-ONLY READY / BLOCKED              = BLOCKED
ORACLE VALUE INTEGRATION READY / BLOCKED = BLOCKED
```

Human-only is blocked by encoding/legal-mask integration, actual trainer
integration, and unexecuted smoke approval. Oracle remains disabled.

## A. Contract and bounded inputs

Latest contract: `/home/youpiter/work/betachess/BetaChess-main/tools/oracle_audit/AUDIT.md`.
This report supersedes the zero-row preflight where data is concerned, but not
its safety gates.

`bounded_inputs_v2.json` records:

- 50 raw PGN files, 44,432,728 bytes, 24,635 games, 23,030 unique GameIDs.
- Selection: first 50 non-BOT accounts from the Antichess top-100 leaderboard.
- API: `max=500&perfType=antichess&rated=true&clocks=true&moves=true&opening=true&tags=true&evals=false`.
- Time coverage: 2026-01-02 to 2026-10-31; 16,641 games in 2026-10.
- Bias: top-rated active leaderboard accounts; recent 500-game cap; not a
  random or complete population sample.
- Bounds: 25,000 games, 5,000,000 positions, 1.5 GiB; 80 GiB free reserve.
- Outputs under `/home/youpiter/work/betachess/BetaChess-main/datasets/human_antichess_preflight`
  and the preflight namespace only.

Acquisition was one request at a time, 1.5 s spacing, 429 wait at least 60 s,
resumable per-account files, temp+rename, checkpoint after each account. No
secrets logged. Raw and prepared hashes are in the manifests.

## B. Human admission and accounting

`prepare_human.py` implements:

- Antichess only; legal replay; Abandoned rejected.
- Average of both ratings >=1500.
- Bullet/blitz admitted; hyper/ultra (<60 s) rejected; rapid/classical
  quarantined.
- Mover-level bot exclusion; bot-vs-bot rejected.
- Dedup by GameId; game-level 85/15 split before extraction.
- 120 positions/game cap; ratings, speed, length, termination, clocks,
  analysis availability, source, and raw factors preserved.

Real accounting:

| Quantity | Count |
|---|---:|
| Games seen | 24,635 |
| Games accepted | 9,823 |
| Games rejected | 14,793 |
| Duplicate GameId | 426 |
| Quarantined rapid | 2 |
| Bot-vs-bot | 0 |
| Human-vs-bot | 0 |
| Bot-mover positions | 0 |
| Positions seen | 494,402 |
| Positions written | 493,414 |
| Capped positions | 988 |
| Train games / rows | 8,397 / 421,382 |
| Validation games / rows | 1,426 / 72,032 |

Rejections: `ABANDONED=107`, `HYPERBULLET_OR_ULTRABULLET=14,260`,
`DUPLICATE_GAME_ID=426`.

Immutable files (preserved):

- `...train.jsonl.gz`
- `...validation.jsonl.gz`
- `...train.manifest.json`, `...validation.manifest.json`, plus sha256
- `...prepare_report.json` plus sha256

Clean manifests:

- `manifests/human_train_candidate_v2.json`: 409,757 rows, 8,397 games,
  candidate blocked by loss integration; sha256 `4dae058e...`.
- `manifests/human_validation_unseen_state_v2.json`: 52,530 rows, 1,399
  games; evaluation only.
- Full validation remains 72,032 rows / 1,426 games.

Cleaning:

- Drop 2,329 exact frozen-eval rows from training.
- Raw clean: 419,053 rows, sha256 `9ef0582f...`.
- Collision filter: remove 9,296 rows in 2,915 games where any legal pawn
  promotion to KING collides with QUEEN in `encoding.encode_action`.
- Candidate noking: 409,757 rows, 8,397 games, sha256 `4dae058e...`.
- Exclusion file: 9,296 rows, sha256 `faa36ea7...`; not silent.

## C. Overlap and transposition accounting

Raw/model-input overlap before remediation:

| Measure | Value |
|---|---:|
| Train rows | 421,382 |
| Validation rows | 72,032 |
| Train raw keys / val raw keys | 322,071 / 59,906 |
| Train input keys / val input keys | 322,745 / 60,000 |
| Raw key overlap | 7,787 |
| Input key overlap | 7,730 |
| Train rows raw-in-val | 86,134 (20.44%) |
| Train rows input-in-val | 85,970 (20.40%) |
| Val rows raw-in-train | 19,571 (27.17%) |
| Val rows input-in-train | 19,502 (27.07%) |

Model-input key is FEN fields 1-4 plus halfmove clock. This matches
`encoding.encode_board` for this dataset: max halfmove clock is 99, below the
channel-14 clip at 100; symmetry augmentation is disabled. Raw key is FEN
fields 1-4 for repetition.

Opening prefixes:

- 4-ply: 622 overlapping prefixes; 350,898 train rows, 66,399 validation rows.
- 8-ply: 2,362 overlapping prefixes; 235,295 train rows, 53,664 validation rows.

Treatment: do not delete broad opening overlap. Keep it in training; evaluate
on the 52,530-row / 1,399-game unseen-state validation subset whose model-input
key does not appear in training. Report the overlap as a generalization
limitation.

Frozen evaluation: 192 positions, 160 raw/input keys; 4 exact keys overlap
training and 2,329 rows were removed. No broad deletion.

## D. Persistent human pool

`human_pool.py` and `build_pool_noking.py` use the 409,757-row candidate.

Capacity/actuals:

- Capacity: 50,000 games, 5,000,000 positions, 2 GiB.
- Actual: 8,397 games, 409,757 rows, 312,832 unique raw keys, 313,491 unique
  input keys, 34,296,312 gz bytes, 448,531,105 row-JSON bytes.
- Per-game cap 120; FIFO retention; no eviction needed.
- Validation/test never admitted.

Sampling: 120,000 rows/iteration, batch 256, grad accumulation 1, 469 updates,
one epoch. 80/20 is **unseen-row/replay-row**, not fresh-game/replay-game.
Bootstrap is unseen rows only.

Realized three iterations (`pool_v3`):

| Iter | Rows | Games | Unseen rows | Replay rows | Games first exposed | Hash |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 120,000 | 8,388 | 120,000 | 0 | 8,388 | `cc26fbfb...` |
| 2 | 120,000 | 8,391 | 96,000 | 24,000 | 6 | `35b47ef9...` |
| 3 | 120,000 | 8,385 | 96,000 | 24,000 | 2 | `6371ec5c...` |

Cumulative 360,000 presentations, 312,000 unique rows. Pairwise overlap:
1-2 `24,000`, 1-3 `13,254`, 2-3 `13,405`. No new game records were added in
this static simulation; `games_first_exposed` is not “new downloads.” The
synthetic `HumanPool.add_game` test covers real new-game admission. No
AlphaZero sample/parameter ratio is claimed.

## E. Model/loss integration

`actual_loss.py`:

- Legal-masked CE from probabilities: renormalize legal mass; target must be
  legal; zero legal mass or illegal target fails closed.
- WDL order `[win, draw, loss]`; `+1` STM -> class 0, `-1` -> class 2.
- Contract loss: `1.5*policy + 0.5*(λ_h*human_value + λ_o*oracle_value)`;
  active-row denominators, not sum of weights.
- Oracle rows excluded from policy CE; oracle policy zero.
- Human λ 0/0.02/0.035/0.05: policy gradient unchanged; human value gradient
  monotone.
- Synthetic tests pass; output `out/actual_loss.json`.

Real data checks:

- 419,053 WDL signs checked: counts `+1=201,387`, `0=15,350`, `-1=202,316`;
  no mismatch.
- 2,000 candidate rows: all targets legal; legal moves min/max/mean
  `1/50/9.526`; 626 forced-move rows; no duplicate encoded legal moves.
- 9,296 rows (2.22%) have a legal king promotion that collides with queen in
  the 4672-action encoding; 1,901 played king promotions. Candidate filter
  removes them explicitly.
- Raw factors: no baked `policy_weight`/`value_weight`; mean policy weight
  0.5591, range 0.07-1.1; value reliability 1.0 for 356,156 and 0.5 for
  62,897.

Current `ChessNet` returns probabilities, not logits. The wrapper is
compatible without architecture change, but actual trainer integration and
legal-mask computation in the data loader are not done. This is a blocker.

## F. Optimizer/scheduler/device

`optimizer_plan.json`:

- Checkpoint only has model state/config; **reset** optimizer and scheduler.
- AdamW, weight decay 0.01, amsgrad false, clip 1.0, one parameter group.
- One epoch: constant LR, no warmup. Proposed adaptation LR `3e-4` (15% of
  base), not `0.002`; candidate smoke-only sweep 1e-4/3e-4/1e-3.
- Batch 256, grad accum 1, 469 updates/iteration, 3 iterations = 1,407
  updates, 360,000 row presentations.
- Device `cuda:0` available; no forward/backward run.
- Architecture from checkpoint metadata: 16 input, 8 blocks, 128 conv, SE 16,
  policy 32, value 64, moves-left 64; strict load; 2,743,821 params; 166
  tensors; round-trip max diff 0.0.

## G. Diagnostics coverage and gaps

Concurrent work is owned elsewhere and untouched:

```text
M  BetaChess-main/config.py
M  BetaChess-main/tools/README.md
?? BetaChess-main/docs/diagnostics_orchestrator_gaps.md
?? BetaChess-main/tests/test_diagnostics_orchestrator_measurement.py
?? BetaChess-main/tests/test_diagnostics_orchestrator_reporter.py
?? BetaChess-main/tools/diagnostics_orchestrator.py
?? git_history.txt
```

The orchestrator interface is:

```bash
python tools/diagnostics_orchestrator.py collect --run <run> --iter 235
python tools/diagnostics_orchestrator.py collect --run <run> --iter-range 220 235 --windows early middle late
```

It defaults historical-only; offline probes opt-in; live telemetry is a stub.
The owner is not identified here; do not edit these files.

| Diagnostic area | Status | Evidence / gap |
|---|---|---|
| Identities | READY | checkpoint/data/config hashes in preflight reports |
| Early/middle/late windows | STUB | orchestrator computes from declared steps; no live run |
| Realized weights/exposure | READY | pool_v3 manifests and weight_resolver |
| Gradients/update | PARTIAL | analytic actual_loss and gradient tests; no live per-head/source gradient |
| Timing/resource | PARTIAL | trainer timers exist; no live run |
| Device/input placement | NOT RUN | no forward; no placement check |
| Legal mask | PARTIAL | 2,000-row pass; 9,296 collision rows removed |
| Oracle | BLOCKED | e3Nc6 verified; g3 unresolved; no loader/integration |
| Live telemetry | MISSING | orchestrator callback stub only |

No synthetic record is presented as live training telemetry. Historical
gradients/activations remain `NOT COLLECTED`.

## H. Proposed smoke command and pilot

**NOT EXECUTED.** The exact proposed eight-step command is:

```bash
/home/youpiter/work/venv/bin/python /home/youpiter/work/betachess/BetaChess-main/tools/human_preflight/preflight_smoke.py \
  --checkpoint /home/youpiter/work/betachess/BetaChess-main/model_data/current_net_b8c128_iter235.pth.tar \
  --train-file /home/youpiter/work/betachess/BetaChess-main/datasets/human_antichess_preflight/prepared/human-antichess-prefight-v1-20261101.train.clean.noking.jsonl.gz \
  --sample-manifest /home/youpiter/work/betachess/BetaChess-main/datasets/human_antichess_preflight/pool_v3/human-antichess-prefight-v1-20261101.iter_001.sample.json \
  --device cuda:0 \
  --batch-size 256 \
  --max-batches 8 \
  --lr 0.0003 \
  --weight-decay 0.01 \
  --grad-clip 1.0 \
  --lambda-h 0.035 \
  --output /home/youpiter/work/betachess/BetaChess-main/tools/human_preflight/out/smoke/iter235_smoke.json \
  --execute
```

Bounds: 8 batches, 2,048 rows, 8 optimizer steps, expected <120 s, disposable
model/optimizer, no checkpoint save, no production pointer, oracle disabled.
Before execution, the trainer/encoding integration and the collision policy
must be reviewed. The command is not authorized by this report.

Pilot proposal (not executed):

- 3 iterations, one epoch, 120,000 rows/iteration, batch 256, 469
  updates/iteration, 1,407 updates.
- 360,000 row presentations; 312,000 unique rows; 8,397 games.
- LR 3e-4 constant; reset optimizer/scheduler.
- Oracle disabled. If an oracle gate later passes, a matched comparison uses
  batch 284 = 256 human + 28 control/oracle, same updates, +10.94% rows; the
  contrast is oracle value versus human replay value, not no extra rows.
- Additional compute is reported, not authorized.

## Final verdicts

```text
HUMAN-ONLY READY / BLOCKED              = BLOCKED
ORACLE VALUE INTEGRATION READY / BLOCKED = BLOCKED
```

Human-only blockers:

1. King-promotion encoding collision: 9,296/419,053 clean rows (2.22%) removed
   from candidate; model cannot represent king promotion. Architecture/encoding
   owner coordination required.
2. Actual trainer integration of legal-masked loss and board/FEN encoding is
   not done; standalone wrapper tested only.
3. No optimizer smoke execution; no live device placement, loss, gradient, or
   telemetry.
4. Static pool has no newly downloaded games after bootstrap; fresh-game
   fraction zero after bootstrap (unseen-row/replay-row is 80/20, not fresh
   game/replay game).

Oracle blockers:

1. Repository promotion decoder is still wrong (`2=n, 3=b`).
2. No `oracle_value` source/loader/zero-policy enforcement integration.
3. g3 node remains unresolved; no certified oracle rows.
4. Oracle training disabled.

No training, optimizer smoke, self-play, oracle ingestion, full oracle
extraction, production pointer change, or repo edit was performed.

Files:

```text
/home/youpiter/work/betachess/BetaChess-main/datasets/human_antichess_preflight/
  bounded_inputs_v2.json
  prepare_human.py
  analyze_overlap.py
  build_clean.py
  filter_encoding_collisions.py
  build_pool_honest.py / build_pool_noking.py
  prepared/...
  pool_v3/...
  manifests/human_train_candidate_v2.json
  manifests/human_validation_unseen_state_v2.json

/home/youpiter/work/betachess/BetaChess-main/tools/human_preflight/
  checkpoint_preflight.py
  actual_loss.py
  legal_mask_check_noking.py
  encoding_collision_check.py
  weight_resolver.py
  preflight_smoke.py
  optimizer_plan.json
  READINESS_V2.md
  out/...
```
