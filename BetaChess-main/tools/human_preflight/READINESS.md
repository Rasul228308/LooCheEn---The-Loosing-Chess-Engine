SUPERSEDED by READINESS_V2.md (real human data acquired; zero-row state preserved as history).

# Supervised Preflight from iter235 — Readiness Report

Date: 2026-11-01
Namespace: `/home/youpiter/work/betachess/BetaChess-main/tools/human_preflight`
Training approval: **NO**
Contract base: `/home/youpiter/work/betachess/BetaChess-main/tools/oracle_audit/AUDIT.md`
(revised after review) plus this report. Older quotas, replay prohibitions,
oracle definitions, and weighting rules are superseded where they conflict.

Scope: bounded preparation and preflight only. No training, self-play, full
oracle extraction, broad download, or production change.

## Verdicts

```text
HUMAN-ONLY READY / BLOCKED       = BLOCKED
ORACLE VALUE INTEGRATION READY / BLOCKED = BLOCKED
```

Human-only blockers:

1. No approved human PGN/export exists in the searched inputs. The branch stops
   with an explicit input request; no download was attempted.
2. The current model returns policy probabilities, not legal-masked policy
   logits. Legal-move-masked CE is specified and tested analytically, but not
   integrated.
3. The standalone human prep/pool components are tested on synthetic PGNs only;
   no real manifest has been produced.

Oracle blockers:

1. Repository promotion decoder is still wrong (`2=n, 3=b` required; current
   code maps `2=b`).
2. No `oracle_value` source, loader, zero-policy enforcement, or integration.
3. `e3Nc6.done` is verified, but the g3 prototype remains
   `UNRESOLVED_MISSING_DEPENDENCIES`; no oracle rows are training-eligible.
4. Oracle policy/moves-left/Q weights are zero by contract, but no live
   integration exists to enforce it.

## Phase 0 ownership note

Concurrent work observed but not modified:

```text
untracked: BetaChess-main/tools/diagnostics_orchestrator.py
size: 16.8 KB
owner: not identified in the file/session
status: read-only inspection; left untouched
```

Its documented interface is:

```bash
python tools/diagnostics_orchestrator.py collect --run <run> --iter 235
python tools/diagnostics_orchestrator.py collect --run <run> --iter-range 220 235 --windows early middle late
```

It is a reporting/orchestration surface with a live-telemetry stub, not a
trainer integration. Our preprocessing, pool, loss, and checkpoint checks are
standalone in this namespace and do not overwrite it. `git_history.txt` is
also a pre-existing untracked file and was not touched.

## A. Bounded input manifest

`bounded_inputs.json`:

- Human input: `UNAVAILABLE`; no approved paths.
- Request: an approved Antichess human PGN/export path plus permission.
- Limits: 50,000 games, 5,000,000 positions, 2 GiB, allowed outputs under this
  namespace only.
- Oracle: fixture-only; `e3c6.done`, `e3Nc6.done`, and the 829-node
  `g2g3_h7h5.book` are allowed for verification prototypes. Full-corpus
  extraction is false.
- Checkpoint: iter235 only; no production pointer change.
- No download, no training, no production changes.

If no input is approved, the human branch remains stopped. This report does not
invent human data or use repo arena/self-play PGNs as human input.

## B. Human train/validation accounting

Real manifests:

- `manifests/human_train_manifest.json`: zero rows, zero games, status
  `BLOCKED_NO_APPROVED_HUMAN_INPUT`.
- `manifests/human_validation_manifest.json`: zero rows, zero games, same
  status.
- Both have `.sha256` sidecars.
- `manifests/human_blocked_manifest.json` records the request and limits.

Synthetic component evidence (`human_prep.py`):

- 6 synthetic games: 2 accepted, 4 rejected.
- Rejections: bot-vs-bot 1, average rating <1500 1, hyper/ultrabullet 1,
  duplicate GameId 1.
- Human-vs-bot: 2 bot-mover positions excluded; 2 human rows retained and
  flagged `opponent_is_bot=true`.
- 6 accepted positions; per-game cap 120; game split before extraction.
- Train/validation game IDs disjoint.
- Checks passed: average rating, speed, bot-mover exclusion, bot-vs-bot
  rejection, human-vs-bot flagging, game-ID dedup, game-level split, per-game
  cap.

Admission contract implemented in the standalone component:

- Antichess only, legal Antichess replay.
- Average of both ratings >=1500; missing rating rejected.
- Initial time <30 seconds (hyper/ultra) rejected.
- Mover identity: `title=BOT` or known bot ID -> bot-mover row excluded.
- Human-vs-bot: only human side rows kept; `opponent_is_bot=true`.
- Bot-vs-bot: whole game rejected.
- Dedup by GameId; split by GameId before position extraction.
- Per-game cap 120 with deterministic even sample.
- Rejection counts at game and position level.

No real human rows are claimed. The zero-row manifests are not evidence of
coverage.

## C. Persistent human pool

`human_pool.py`:

- Human-only; validation/test games rejected by `add_game`.
- Capacity: 50,000 games, 5,000,000 positions, 2 GiB (configured; no real data).
- Per-game cap: 120 positions.
- Fresh/replay fractions: 0.80/0.20; bootstrap uses fresh only, replay begins
  after exposure.
- Retention: FIFO game eviction; duplicates ignored.
- Immutable sample manifest: iteration, mode, fresh/replay game IDs, row IDs,
  manifest hash, one-epoch batch count.
- One epoch: batch 256, grad accumulation 1, updates `ceil(rows/256)`.

Synthetic tests passed: human-only, validation exclusion, duplicate handling,
bootstrap, fresh/replay, manifest hash stability, capacity and per-game cap.

No universal AlphaZero sample-to-parameter ratio is claimed. Exposure is
reported per iteration.

## D. Oracle verification evidence

Verified held-out family:

```text
file: e3Nc6.done
sha256: 959823cb693597f2f64c2c992b8b011f2defe6576e4a18e27e292ff6a2fe2c9e
verifier: /home/youpiter/work/watkins/LOSINGv1/verify
verifier_sha256: c35a00170c3d3c18dab27ad13cdb99e8fefbb5997a180d2da3cd77c047173af4
command: ./verify .../e3Nc6.done
result: OK
tree size: 11,095,996
tb4 0; trans 340,049; terminal 907,676; internal 9,848,271
forced 5,139,472; MAXREV 40 maxdp 125
prolog: e2e3 b8c6 f1a6 b7a6 a2a4
```

This is a held-out proof-family verification, not a training corpus.

`e3c6.done` remains verified. `easy12.done` and `TEMP.proof` fail. The other
proof trees remain unverified.

g3 dependency-closure prototype:

```text
book: g2g3_h7h5.book
sha256: a31d329e226d86c654400e380be460e08d6163572708afbdd851f64190958abd
node: 3, h7h5, side White, marker WHITE_WIN
candidate WDL_STM: +1
fen: rnbqkbnr/ppppppp1/8/7p/8/6P1/PPPPPP1P/RNBQKBNR w - - 0 2
legal moves: 21
closure: 826 nodes, 57 leaves, 0 terminal, 57 unresolved
certified_wdl_stm: null
status: UNRESOLVED_MISSING_DEPENDENCIES
oracle_eligible: false
```

This proves the dependency-closure method and the refusal to promote a bare
`won` flag. It does not certify a g3 row.

Oracle fixture remains isolated in
`/home/youpiter/work/betachess/BetaChess-main/tools/oracle_audit/fixture/`. Oracle policy,
moves-left, and Q weights are exactly zero in the contract.

## E. Resolved architecture/loss/optimizer/scheduler/device

`checkpoint_preflight.py` (read-only) verifies:

- Checkpoint SHA-256 `b20d78c...`; keys only `model_state_dict`,
  `model_config`.
- Architecture instantiated from metadata: 16 input channels, 8 residual
  blocks, 128 conv channels, SE 16, policy 32, value FC 64, moves-left FC 64;
  strict load, 2,743,821 parameters, 166 state tensors.
- No optimizer or scheduler state in checkpoint.
- Device: CUDA available; no model/input placement or forward was run.
- Current cosine+5-warmup path: first-epoch LR `2e-06` = 0.001 × base
  `0.002`; after one scheduler step `0.0004016`. Not usable for one epoch.
- Proposed: reset optimizer/scheduler; constant LR `0.002` (or step gamma 1.0),
  weight decay `0.01`, clip `1.0`, first/last LR `0.002`.
- Disposable checkpoint save/load round-trip: max parameter difference `0.0`.
- Update budget: `ceil(N_train/256)`, grad accumulation 1, one epoch.

Loss contract (`loss_contract.py`):

- WDL order `[win, draw, loss]`; `+1` White-to-move win -> class 0; `-1`
  Black-to-move loss -> class 2.
- Legal-masked policy CE: illegal target rejected; only legal logits
  contribute.
- Source-normalized active-head means:
  `L = 1.5*Σ(mp*wp*CEp)/Np + 0.5*(λ_h*Σ(mh*wvh*CEvh)/Nh + λ_o*Σ(mo*CEvo)/No)`.
- Human value λ tested at 0/0.02/0.035/0.05; policy gradient unchanged;
  human value gradient monotone.
- Oracle policy exactly zero; policy denominator counts only 2 human rows even
  with 2 oracle rows.
- Current `ChessNet` lacks legal-masked logits; this is an integration blocker,
  not a training result.

## F. Diagnostics coverage and gaps

Status: `EXISTS`, `PARTIAL`, `MISSING`, `NOT RUN`. Synthetic records are never
presented as live telemetry.

| Diagnostic | Status | Entry point | Required telemetry | Cost | Failure | Validation |
|---|---|---|---|---|---|---|
| Checkpoint identity/arch | EXISTS | `checkpoint_preflight.py` | sha, size, config, strict load | L | hash/arch mismatch | script passes |
| Early/middle/late windows | MISSING | no live run | window id, step range, metrics | M | missing window | proposed `test_window_manifest` |
| Realized weights/exposure | PARTIAL | `human_pool.py`, `loss_contract.py` | row IDs, fresh/replay, weight sums | L | manifest mismatch | synthetic tests |
| Gradients/update evidence | PARTIAL | repo `gradient_audit`; `loss_contract.py` | per-head/source, pre/post-clip, param delta | M | nonfinite/zero/unchanged | analytic + repo tests |
| Timing/resource | EXISTS | trainer timers / `perf_iteration` | data/fwd/bwd/gap, VRAM | L/M | >1.2× budget | repo perf tests |
| Device/input placement | PARTIAL | checkpoint preflight | requested/actual device, tensor placement | L | mismatch | no forward run |
| Finite loss/grad | PARTIAL | analytic loss; repo audit | loss finite, grad finite, step applied | L | any nonfinite | synthetic + repo |
| Oracle gate | PARTIAL | `e3Nc6` verifier; g3 prototype | source/verifier hash, closure, status | H | unverified/ unresolved | verifier + prototype |
| Human admission/split | PARTIAL | `human_prep.py` | rejection counts, game IDs, split | L | leak/ bot row | synthetic PGN tests |
| Pool sampling | PARTIAL | `human_pool.py` | fresh/replay, row IDs, hash | L | duplicate/leak | synthetic tests |
| Legal-mask policy CE | MISSING | `ChessNet` returns probs | logits, legal masks | M | illegal mass | `loss_contract.py` only |
| Source-normalized loss | PARTIAL | `loss_contract.py` | denominators, λ, weighted loss | L | batch-mean dilution | analytic tests |
| Live training telemetry | NOT RUN | no run | all above | — | fabrication | must stay `NOT COLLECTED` |

Missing live measurements: early/middle/late windows, real optimizer update
evidence, real per-head/source gradients, real device placement, real admission
counts, real pool exposure, and real oracle integration. These are explicitly
`NOT RUN`/`MISSING`, not zero.

## G. Preflight tests and proposed smoke command

Run tests:

```bash
cd /home/youpiter/work/betachess/BetaChess-main/tools/human_preflight
/home/youpiter/work/venv/bin/python checkpoint_preflight.py
/home/youpiter/work/venv/bin/python human_prep.py
/home/youpiter/work/venv/bin/python human_pool.py
/home/youpiter/work/venv/bin/python loss_contract.py
```

All are synthetic/read-only. They do not authorize a training run.

Proposed smoke command — **NOT EXECUTED**, blocked by human input and legal-mask
integration:

```bash
/home/youpiter/work/venv/bin/python preflight_smoke.py \
  --checkpoint /home/youpiter/work/betachess/BetaChess-main/model_data/current_net_b8c128_iter235.pth.tar \
  --train-manifest /home/youpiter/work/betachess/BetaChess-main/tools/human_preflight/manifests/human_train_manifest.json \
  --val-manifest /home/youpiter/work/betachess/BetaChess-main/tools/human_preflight/manifests/human_validation_manifest.json \
  --device cuda:0 \
  --batch-size 284 --grad-accum 1 \
  --max-batches 8 --max-steps 8 --max-seconds 120 \
  --lr 0.002 --scheduler constant \
  --output /home/youpiter/work/betachess/BetaChess-main/tools/human_preflight/out/smoke \
  --copy-model --reset-optimizer --no-save --no-production-pointer \
  --oracle disabled
```

Bounds: 8 batches/steps, 284 rows/batch, one epoch fragment, 120 s, disposable
model/optimizer copies, isolated output, no production pointer. The train
manifest has zero rows, so this command cannot run until approved human data
exists.

## H. Proposed short pilot budget — not executed

Human-only pilot, once input and legal-mask integration exist:

- 3 iterations, one epoch each.
- Up to 120,000 training positions/iteration, subject to actual input.
- Batch 256 human rows; grad accumulation 1; updates `ceil(N_train/256)`.
- Expected updates at 120k: 469/iteration, 1,407 total.
- Human exposure: up to 360,000 row presentations.
- Fresh/replay 0.80/0.20; replay starts after exposure.

Matched oracle comparison, if the oracle gate passes:

- Batch 284: 256 human rows + 28 control/oracle rows.
- Arm H: 28 human replay rows.
- Arm O: 28 verified oracle value-only rows.
- Same human fresh rows, same batch size, same update count, same one-epoch
  schedule.
- Additional compute versus human-only: 284/256 = 10.94% rows, same optimizer
  updates; no extra iterations.
- Remaining confound: control rows are human replay, oracle rows are proof
  states; the contrast is oracle value versus replay value, not oracle versus
  no extra rows.
- Oracle policy/moves-left/Q weights remain zero.
- If the oracle gate fails, do not run Arm O; propose human-only pilot only.

## Files

```text
bounded_inputs.json
checkpoint_preflight.py
human_prep.py
human_pool.py
loss_contract.py
READINESS.md
manifests/human_blocked_manifest.json
manifests/human_train_manifest.json
manifests/human_train_manifest.sha256
manifests/human_validation_manifest.json
manifests/human_validation_manifest.sha256
out/checkpoint_preflight.json
out/human_prep_report.json
out/human_pool_report.json
out/loss_contract.json
```

No repo files were edited. No production pointer, checkpoint, or dataset was
changed. No download occurred.
