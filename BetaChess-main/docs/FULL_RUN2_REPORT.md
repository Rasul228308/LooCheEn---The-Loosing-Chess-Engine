# Full run 2 report

Status: complete 2026-11-25. Training, evaluation and the default arena are
done. No promotion, no production pointer change, no push.

## Scope and approval

The approved plan allowed four unseen months (2025-12, 2026-01, 2026-02,
2026-03) with a three-month fallback if 2026-03 was not ready within 60
minutes. The 2026-03 shard job ended with `rc=124` at
`2026-11-25T00:45` (`diagnostics/logs/p4_remaining_months_status.txt`); no
builder process was live. The run therefore used the approved fallback:
2025-12, 2026-01 and 2026-02.

Pool:

| Month | Rows |
|---|---:|
| 2025-12 | 4,405,232 |
| 2026-01 | 4,380,315 |
| 2026-02 | 4,317,350 |
| **Total** | **13,102,897** |

`floor(13,102,897 / 256 / 1000) * 1000` = **51,000 steps**. Samples consumed:
**13,056,000**, or **99.64%** of one pass. There was no second epoch.

## Pre-flight evidence

- Base: `model_data/full1_iter1.pth.tar`, 11,054,055 bytes, sha256
  `ed1655a6a12992ee5c5c38574a5301b6de10f6afc389a25a1bf3738e154918d6`.
- Optimizer sidecar: `model_data/full1_iter1.pth.tar.resume.pt`, sha256
  `511b214dbda741178635f30390d4f510201fa583ee263aa9566a6656f22a1e1b`,
  `optimizer_steps=206000`, 98 optimizer tensors.
- Pool gates: rows equal report, verification and shard rows; duplicate legal
  rows 0; top-mover rows 0; API/held-out/bot/frozen gates clean; gid overlaps 0
  for all three month pairs. Artifact:
  `diagnostics/logs/p4_integrity_gates_full2.json`.
- Pool dry run: 13,102,897 rows, shard rows exact, eight sample batches, RSS
  907 MB.
- Entry probe: CE **1.451164**, delta **+0.000089** from the reference
  1.451075, inside the allowed +/-0.003.
- Disk: `/mnt/c` had 92 GB free at launch and 92 GB after completion (floor
  25 GB). No GPU compute consumers at launch. No builders were live to
  SIGSTOP; 2026-03 had already failed.

## Training

| Item | Value |
|---|---|
| Base | full1 final + full1 optimizer sidecar |
| Data | unseen regular P1 months 2025-12, 2026-01, 2026-02 |
| Batch | 256 |
| Steps | 51,000 |
| LR | 3e-4 constant, no new warmup |
| `legal_mass_lambda` | 1.0 |
| Top-mover multiplier | 1.0 |
| Sampler | block shuffle, 512-row chunks, seed 235 |
| Passes | 1; deterministic chunk order |
| AMP / clip | enabled / 1.0 |
| Restarts | 0 (attempt 1 exited 0) |
| Train loop | 2,709.293 s |
| Throughput | 18.824 steps/s, 4,819 samples/s |
| Peak VRAM | 261.9 MB |

Coverage rule: one pass; each 512-row chunk is visited once per pass in a
seeded chunk order, with rows shuffled inside the chunk. A resume restores the
saved pass index and skips already-consumed batches, so it continues the same
pass order rather than reshuffling mid-pass. Full2 never needed that path.

Probe CE (20,000 rows): baseline 1.451164; 5k 1.450529; 10k 1.451678;
15k 1.449076; 20k 1.447610; 25k 1.448031; 30k 1.446095; 35k 1.446501;
40k 1.444974; 45k 1.443924; 50k **1.445373**. No abort rule fired.
Grad norm mean 0.9995, max 4.4348, 19 non-finite events handled by AMP.
Clip fraction 0.4452.

Final checkpoint: `model_data/full2_iter1.pth.tar`, 11,051,475 bytes, sha256
`da5fd38ae0cf29a7e7e598ac4e90f0ed2afae167791a809761b1d18293430270`.
Sidecar: `model_data/full2_iter1.pth.tar.resume.pt`, sha256
`c0a5462df26d45f1d40f37a1263f30faf8f4251d04b2eb11ae726f71343570f8`.
Milestones every 10,000 steps and the 50,000 milestone were kept.

## Evaluation

Inference only, same five frozen sets and the same `pilot_eval.py` harness used
for full1. Lower CE is better. `api_eval` is reported casefold unless labelled
exact.

| Set | full2 CE | full1 CE | delta | full2 top-1 | full1 top-1 | full2 top-5 | full2 value CE |
|---|---:|---:|---:|---:|---:|---:|---:|
| validation | 1.432564 | 1.439963 | -0.007400 | 0.513117 | 0.511743 | 0.837391 | 0.699759 |
| account_validation | 1.438026 | 1.446356 | -0.008330 | 0.512346 | 0.511887 | 0.833230 | 0.698578 |
| both_heldout | 1.454869 | 1.459924 | -0.005054 | 0.503140 | 0.514976 | 0.832827 | 0.786127 |
| api_eval, casefold | 1.493861 | 1.499767 | -0.005906 | 0.497135 | 0.496720 | 0.830758 | 0.711836 |
| api_eval, exact | 1.464660 | 1.473446 | -0.008786 | 0.508445 | 0.507504 | 0.836892 | 0.716731 |
| top_mover | 1.414562 | 1.409886 | +0.004676 | 0.521972 | 0.525172 | 0.848953 | 0.678024 |

CE improved by 0.0051-0.0088 on four sets and regressed by 0.0047 on
`top_mover`. Top-1 is mixed and within about 0.01.

Legal mass fell slightly but stayed near 0.996:

| Set | full2 legal mass | full1 legal mass |
|---|---:|---:|
| validation | 0.996655 | 0.996765 |
| account_validation | 0.996710 | 0.996825 |
| both_heldout | 0.996860 | 0.997109 |
| api_eval, casefold | 0.995918 | 0.996056 |
| top_mover | 0.995902 | 0.996026 |

King-promotion rows (decision rows whose played move is a king promotion):

| Set | king n | full2 top-1 | full1 top-1 | full2 mean p | full1 mean p |
|---|---:|---:|---:|---:|---:|
| validation | 3,553 | 0.668731 | 0.657191 | 0.406707 | 0.402385 |
| account_validation | 2,006 | 0.669492 | 0.660518 | 0.413420 | 0.407108 |
| both_heldout | 42 | 0.500000 | 0.595238 | 0.358919 | 0.366567 |
| api_eval, exact | 996 | 0.700803 | 0.685743 | 0.409577 | 0.408602 |
| api_eval, casefold | 3,122 | 0.687700 | 0.671365 | 0.408281 | 0.408259 |
| top_mover | 1,423 | 0.671820 | 0.665495 | 0.409992 | 0.407956 |

The `both_heldout` king count is only 42 rows, so its move is not informative.

Artifacts: `diagnostics/logs/full_run2_eval.json` (sha256
`22e7098b1b704d2059d68430de8fe854870a4397e168ce897df5cecae87b0b5a`)
and `diagnostics/logs/full_run2_eval.log`.

## Arena

Default tournament settings: 150 seeded, distinct, non-forced validation
openings, both colours, 400 reads, tau 0.5 for 8 plies, 4 workers, 120-fullmove
cap. Each pairing is 300 games. No SPRT boundary was crossed.

| Pairing | W/D/L | Score | Pair Elo (95% CI) | LLR | SPRT |
|---|---|---:|---:|---:|---|
| full2 vs full1 | 145/34/121 | 0.5400 | +27.9 (-27.7 to +83.4) | +0.473 | inconclusive |
| full2 vs iter236 | 202/21/77 | 0.7083 | +154.1 (+93.3 to +215.0) | +2.799 | inconclusive |

Total 600 games in 2,251.2 s, 959 games/h.

Bradley-Terry fit over both pairings, anchored at full1 = 0 because iter235
was not part of this requested arena:

| Model | Games | W/D/L | Score | Elo | 95% CI |
|---|---:|---|---:|---:|---|
| full1 | 300 | 121/34/145 | 0.4600 | 0 (anchor) | - |
| full2 | 600 | 347/55/198 | 0.6242 | +27.9 | -5.8 to +66.8 |
| iter236 | 300 | 77/21/202 | 0.2917 | -126.3 | -179.3 to -74.2 |

Restricted to games where **no king promotion was available at any point**
(368 of 600 games), with the same Bradley-Terry fit anchored at full1 = 0:

| Model | Games | W/D/L | Score | Elo | 95% CI |
|---|---:|---|---:|---:|---|
| full1 | 175 | 76/24/75 | 0.5029 | 0 (anchor) | - |
| full2 | 368 | 212/34/122 | 0.6223 | -2.0 | -46.7 to +45.0 |
| iter236 | 193 | 46/10/137 | 0.2642 | -179.9 | -249.6 to -113.0 |

Pair scores in this subset:

| Pairing | W/D/L | Score |
|---|---|---:|
| full2 vs full1 | 75/24/76 | 0.4971 |
| full2 vs iter236 | 137/10/46 | 0.7358 |

The full arena's +27.9 Elo for full2 comes from games where a king promotion
was available: full2 scored 70/10/45 (0.600) in those games against full1.
When no king promotion is available, full2 and full1 are level
(75/24/76, 0.497), and the fitted difference is -2.0 Elo.

Pairing king detail:

| Pairing | played games | score | available games | score |
|---|---:|---:|---:|---:|
| full2 vs full1 | 50 | 0.580 | 125 | 0.600 |
| full2 vs iter236 | 47 | 0.734 | 107 | 0.659 |

Artifacts:

- `diagnostics/logs/arena_full2_vs_full1.json`, sha256
  `166a3e1e33442de39b122739f63e3c70a9b6728939f1e04cc8391f3814d5d71d`.
- `diagnostics/logs/arena_full2_vs_iter236.json`, sha256
  `bba5a11757f54e7b92f5e1aee67b7001e220d01a2197d4c2f5465c72abbef348`.
- `diagnostics/logs/arena_full2_tournament.json` (combined plus restricted
  table), sha256
  `f364b386dfff0b4fe5bd3c94062f9287974ec9cc09d052e17dff55a89d954b91`.

## Does the CE gain carry over to Elo?

Only weakly. Full2 improves decision CE by 0.005-0.009 on four of five frozen
sets, yet the paired arena result against full1 is +27.9 Elo with a confidence
interval that includes zero, and the SPRT is inconclusive. In games with no
king promotion available the Elo difference is -2.0, so the CE gain does not
translate into a general strength gain. The positive full-arena result is
concentrated in king-promotion-available games, consistent with the improved
king-promotion top-1 on validation and api_eval. On `top_mover`, CE got worse.

This is a small, mixed improvement, not a promotion result. The production
pointer remains iter236.

## Full1 coverage histogram

Full1 consumed 206,000 batches of 256. Its four training segments began at
batch 0 after each of the three training restarts, with segment lengths
8,500, 13,500, 2,000 and 182,000 batches. Replaying the block-shuffle sampler
(seed 235, 512-row chunks, 103,193 batches per pass) gives:

| Times seen | Rows | Share |
|---|---:|---:|
| 0 | 0 | 0.00% |
| 1 | 5,447,998 | 20.62% |
| 2 | 17,814,478 | 67.43% |
| 3+ | 3,154,944 | 11.94% |
| - of which 4+ | 1,795,366 | 6.80% |

No row was unseen. The restarts re-read the beginning of the pass, so early
chunks were seen three or four times while the tail of the second pass was
never reached. This is a deterministic reconstruction from the sampler, not a
per-row counter recorded during training. Artifact:
`diagnostics/logs/full1_coverage_hist.json`, sha256
`8da9df505666f2ab0c4aa727f8b1c5720fff3ec15a9388a436c6621a24efd182`.

## Decision

No promotion and no pointer change. The result is recorded for the next gate
decision. Builders were not restarted because their 2026-03 job had already
failed and no builder process was live.
