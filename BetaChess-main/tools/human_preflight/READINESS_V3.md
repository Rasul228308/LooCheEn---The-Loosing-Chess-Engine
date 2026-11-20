# Supervised Preflight from iter235 — Readiness V3

Date: 2026-11-02
Training approval: **NO**
Canonical app root: `/home/youpiter/work/betachess/BetaChess-main`
Git root: `/home/youpiter/work/betachess`

Verdicts:

```text
HUMAN-ONLY READY / BLOCKED              = BLOCKED
ORACLE VALUE INTEGRATION READY / BLOCKED = BLOCKED
```

Human data and encoding are repaired, but the king-promotion remap is pending
owner review. Remaining human blocker: trainer/loss integration and a
separately authorized smoke. Oracle remains disabled.

## A. Contract / bounded inputs

Latest contract: `tools/oracle_audit/AUDIT.md` plus this report.
Numerical register: `docs/NUMERICAL_DECISIONS.md`.

Bounded inputs:

- 50 raw PGNs, 44,432,728 bytes, 24,635 games, 23,030 unique GameIDs.
- 50 top non-BOT Antichess accounts; max 500 recent rated games each.
- Coverage 2026-01-02 through 2026-10-31; 16,641 games in 2026-10.
- Bias: top-rated active leaderboard, recent cap, not random/complete.
- Bounds: 25,000 games / 5,000,000 positions / 1.5 GiB / 80 GiB reserve.
- Bounded manifest: `datasets/human_antichess_preflight/bounded_inputs_v3.json`.
- Outputs: `datasets/human_antichess_preflight/` only.
- Acquisition: one request at a time, 1.5 s spacing, >=60 s after 429,
  resumable per-account files, temp+rename, checkpoint per account, hashes in
  `raw/acquisition_meta.json`; no secrets logged.
- No training, optimizer smoke, oracle ingestion, or production pointer change.

## B. Corrected Lichess speed accounting

No exported `Speed` header is present in these PGNs; speed is derived from
`TimeControl`. Official rule (Lichess FAQ, retrieved 2026-11-02):

```text
estimated = initial_seconds + 40 * increment
<= 29 UltraBullet
<= 179 Bullet
<= 479 Blitz
<= 1499 Rapid
>= 1500 Classical
```

Old v1 used `initial < 60` as a hyper/ultra cutoff. That is superseded.

Reprocessing 24,635 raw games:

| Measure | Count |
|---|---:|
| Old hyper (initial 30-59) | 9,192 |
| Old ultra (initial <30) | 5,068 |
| Old Blitz -> new Rapid | 20 |
| Restored to Bullet | 14,260 |
| New Bullet | 20,363 |
| New Blitz | 4,250 |
| New Rapid (quarantined) | 22 |

V2 admission:

| Quantity | Count |
|---|---:|
| Games accepted | 22,846 |
| Games rejected | 1,744 |
| Duplicate GameID | 1,600 |
| Abandoned | 144 |
| Rapid quarantined | 22 |
| No-row games | 23 |
| Positions seen | 1,156,264 |
| Positions written | 1,154,254 |
| No human rows (zero-ply/no-row) | 23 |
| Train games / rows | 19,474 / 983,132 |
| Validation games / rows | 3,372 / 171,122 |

`prepared/...v2-20261102.prepare_report.json` records the rule and counts.
`...speed_reprocess.json` records restored/reclassified examples.

## C. King-promotion diagnosis and fix

Reproduced with exact paths:

```text
FEN: 8/4P3/8/8/8/8/8/4k3 w - - 0 1
Legal: e7e8k, e7e8q, e7e8r, e7e8b, e7e8n
Old encoding: K and Q both 3803
Old decode: 3803 -> e7e8q
Files: encoding.py::encode_action/decode_action
       native_core/src/movegen.rs::encode_move_parts/decode_action
```

Cause: 73 planes have no king-promotion plane; the old code put K on the queen
plane. Native tests encoded the collision as expected behavior, so the C/Python
tests missed the label/decoding defect.

Smallest patch, no action-space or checkpoint-shape change:

- King promotion uses pawn-irrelevant knight planes 56..58:
  straight / capture-left / capture-right.
- Q remains on its existing plane.
- `decode_action` returns K for pawn planes 56..58.
- Both colors and both capture directions covered.

Evidence:

```text
e7e8: Q 3803, K 3852, R 3860, N 3861, B 3862
e7f8: Q 3831, K 3854, R 3866, N 3867, B 3868
e2f1 black: Q 924, K 934, R 946, N 947, B 948
duplicate legal encodings in v2 clean: 0
played K promotions in v2 clean: 4,518
```

Tests: `tests/test_core.py::EncodingTests` 3 pass (new exact roundtrip),
Rust `cargo test --lib` 38 pass, rebuilt native wheel, `test_native` 18 pass,
`test_arena_audit` 11 pass / 2 skipped, `test_watkins_book` 7 pass / 4 skipped.
The single `test_core` failure is the pre-existing obsolete string `source`
assertion, unrelated to this patch. The remap remains pending owner review.

## D. Human manifests and overlap

Files:

- `datasets/human_antichess_preflight/prepared/...v2-20261102.train.clean.jsonl.gz`
  - 977,527 rows / 19,474 games
  - sha256 `2395820e55eb1830f5add8d2d877697a4055a58fa1e352226c63b26488548e47`
- `...validation.unseen_state.jsonl.gz`
  - 122,729 rows / 3,293 games
  - sha256 `73ff0d401ba052c05ad3fcc8316e55aa60a1f720b5e1758625c95220e5610c5a`
- `...train.manifest.json` v2, 983,132 rows / 19,474 games
- `...validation.manifest.json` v2, 171,122 rows / 3,372 games
- v3 candidate manifests: `datasets/human_antichess_preflight/manifests/human_train_candidate_v3_20261102.json`,
  `datasets/human_antichess_preflight/manifests/human_validation_unseen_state_v3_20261102.json`

Cleaning: 5,605 exact frozen-eval rows dropped; 5,605 rows from 5 keys.
Unseen-state validation removes train-key rows; 122,729 rows remain.

Overlap:

| Measure | Count |
|---|---:|
| Raw train/val keys | 17,732 |
| Model-input train/val keys | 17,487 |
| Train rows raw-in-val | 17,732 (1.80%) |
| Train rows input-in-val | 17,487 (1.78%) |
| Val rows raw-in-train | 17,732 (10.36%) |
| 4-ply prefixes | 1,026 |
| 8-ply prefixes | 4,510 |
| Frozen eval train keys | 5 |

Policy: keep broad opening overlap in training; evaluate on the unseen-state
subset; do not merge families or silently delete large fractions.

Model-input key is FEN fields 1-4 + halfmove clock; max halfmove is 99, below
the channel-14 clip at 100. Symmetry augmentation is off.

## E. Pool v4

Source: v2 clean, 977,527 rows / 19,474 games.

- Capacity 50,000 games / 5,000,000 rows / 2 GiB.
- Actual 19,474 games, 977,527 rows, 734,025 raw keys, 736,062 input keys,
  81,389,602 gz bytes, 1,068,405,521 row-JSON bytes.
- 120 positions/game cap; FIFO; validation never admitted.
- 120,000 rows/iteration, batch 256, grad accumulation 1, 469 updates.
- 80/20 is unseen-row/replay-row, not fresh-game/replay-game.

| Iter | Rows | Games | Unseen | Replay | First exposed | Hash |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 120,000 | 19,269 | 120,000 | 0 | 19,269 | `fcd1beca...` |
| 2 | 120,000 | 19,304 | 96,000 | 24,000 | 148 | `e08c14e0...` |
| 3 | 120,000 | 19,301 | 96,000 | 24,000 | 27 | `a573042c...` |

Cumulative 360,000 presentations; 312,000 unique rows. No new game records
were added in this static simulation; `HumanPool.add_game` covers real new
admissions. No AlphaZero sample/parameter claim.

## F. Actual loss and weights

`actual_loss.py` passes:

- Probability-conditioned legal-masked CE; legal mass renormalized; illegal
  target/zero legal mass fail closed.
- WDL [win, draw, loss]; `+1 -> 0`, `-1 -> 2`.
- Source-normalized active means: `1.5*policy + 0.5*(λ_h*human_value + λ_o*oracle_value)`.
- Oracle rows excluded from policy CE; oracle policy zero.
- Human value gradient monotone with λ_h 0/0.02/0.035/0.05; policy gradient
  unchanged.
- 2,000 v2 rows: all targets legal; no duplicate legal encodings; forced moves
  handled.
- 977,527 v2 WDL signs checked: `+1=469,884`, `0=35,701`, `-1=471,942`; no
  mismatch.

`weight_resolver_v2.py`: 977,527 rows, zero baked weights; mean policy weight
0.5482, range 0.07-1.1; value reliability 1.0 for 778,624 and 0.5 for 198,903.
No source default multiplied.

No trainer integration yet. The wrapper is compatible with the probability
interface without architecture changes.

## G. Scheduler/device and diagnostics

Scheduler proposal: reset optimizer/scheduler; constant LR `3e-4` (15% of base),
no warmup; weight decay 0.01; clip 1.0; 469 updates/iteration; 3 iterations =
1,407 updates. `0.002` is not assumed safe.

Device `cuda:0` available; no forward/backward/placement run.

Diagnostics coverage:

| Area | Status | Evidence |
|---|---|---|
| identities | READY | checkpoint/data/config hashes |
| early/middle/late windows | STUB | orchestrator computes from declared steps; no live run |
| realized weights/exposure | READY | pool v4 manifests |
| gradients/update | PARTIAL | analytic/synthetic only; no live per-head/source |
| timing/resource | PARTIAL | trainer timers exist; no run |
| device/input placement | NOT RUN | no forward |
| legal mask | READY | 2,000-row v2 pass; 0 collisions |
| oracle | BLOCKED | e3Nc6 verified; g3 unresolved; no loader |
| live telemetry | MISSING | orchestrator callback stub |

Concurrent work is untouched: `config.py`, `tools/README.md`, and the untracked
diagnostics orchestrator/tests/docs. No synthetic record is called live.

## H. Proposed smoke (not executed)

```bash
/home/youpiter/work/venv/bin/python /home/youpiter/work/betachess/BetaChess-main/tools/human_preflight/preflight_smoke.py \
  --checkpoint /home/youpiter/work/betachess/BetaChess-main/model_data/current_net_b8c128_iter235.pth.tar \
  --train-file /home/youpiter/work/betachess/BetaChess-main/datasets/human_antichess_preflight/prepared/human-antichess-prefight-v2-20261102.train.clean.jsonl.gz \
  --sample-manifest /home/youpiter/work/betachess/BetaChess-main/datasets/human_antichess_preflight/pool_v4/human-antichess-prefight-v2-20261102.iter_001.sample.json \
  --device cuda:0 --batch-size 256 --max-batches 8 \
  --lr 0.0003 --weight-decay 0.01 --grad-clip 1.0 --lambda-h 0.035 \
  --output /home/youpiter/work/betachess/BetaChess-main/tools/human_preflight/out/smoke/iter235_smoke.json \
  --execute
```

Bounds: 8 batches, 2,048 rows, 8 steps, expected <120 s, disposable state, no
save, no production pointer, oracle disabled. Not authorized.

Pilot (not executed): 3 iterations, 120,000 rows/iteration, batch 256, 469
updates, 1,407 total, LR 3e-4 constant. Oracle disabled. A future matched
oracle arm is batch 284 = 256 human + 28 control/oracle, same updates, +10.94%
rows; additional compute and confound documented.

## Verdicts

```text
HUMAN-ONLY READY / BLOCKED              = BLOCKED
ORACLE VALUE INTEGRATION READY / BLOCKED = BLOCKED
```

Human blockers: no actual trainer/loss integration; no authorized smoke; no
live diagnostics/device evidence. Data, pool, encoding, manifests, and
standalone loss tests are ready.

Oracle blockers: no oracle source/loader; g3 remains unresolved; oracle
training disabled. The Watkins promotion decoder was fixed and tested
(2=N, 3=B, 4=R, 5=Q, 6=K).

No training, optimizer smoke, promotion, full oracle extraction, production
pointer change, or broad download was performed.
