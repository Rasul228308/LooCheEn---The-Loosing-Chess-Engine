# Full run 3 report

Status: complete 2026-11-25. Training, evaluation and the default arena are
done. No promotion, no production pointer change, no push.

## Scope

Full3 was approved as the next continuation after full2: one pass over the
newly built regular P1 month 2026-03, starting from the full2 final checkpoint
and its optimizer sidecar. The pool is only 2026-03; it does not include any
top-mover stratum.

| Item | Value |
|---|---:|
| Pool rows | 4,512,421 |
| Games | 91,214 |
| Shard rows | 4,512,421 |
| Steps | 17,000 |
| Samples | 4,352,000 |
| One-pass share | 96.44% |

`floor(4,512,421 / 256 / 1000) * 1000` = **17,000 steps**.

## Pre-flight evidence

- Base: `model_data/full2_iter1.pth.tar`, 11,051,475 bytes, sha256
  `da5fd38ae0cf29a7e7e598ac4e90f0ed2afae167791a809761b1d18293430270`.
- Optimizer sidecar: `model_data/full2_iter1.pth.tar.resume.pt`, sha256
  `c0a5462df26d45f1d40f37a1263f30faf8f4251d04b2eb11ae726f71343570f8`,
  `optimizer_steps=51000`, 98 optimizer tensors.
- 2026-03 shards were rebuilt after the earlier `rc=124` timeout. Postfilter,
  shards and top-mover mask all returned 0.
- Pool gates: report, verification and shard rows all 4,512,421; duplicate
  legal rows 0; top-mover rows 0; API/held-out/bot/frozen gates clean.
  Artifact: `diagnostics/logs/p4_integrity_gates_full3.json`.
- Pool dry run: 4,512,421 rows, shard rows exact, eight sample batches, RSS
  696 MB.
- Entry probe: CE **1.443943**, delta **-0.001430** from the full2 final probe
  1.445373, inside the allowed +/-0.003.
- Disk: `/mnt/c` had 91 GB free. Builders for 2026-04..2026-06 were SIGSTOPped
  before training and resumed afterwards.

## Training

| Item | Value |
|---|---|
| Base | full2 final + full2 optimizer sidecar |
| Data | unseen regular P1 month 2026-03 |
| Batch | 256 |
| Steps | 17,000 |
| LR | 3e-4 constant, no new warmup |
| `legal_mass_lambda` | 1.0 |
| Top-mover multiplier | 1.0 |
| Sampler | block shuffle, 512-row chunks, seed 235 |
| Passes | 1; deterministic chunk order |
| AMP / clip | enabled / 1.0 |
| Attempts | 4 (3 speed-gate aborts, then success from the crash checkpoint) |
| Final segment | step 11,221 -> 17,000 in 593.204 s |
| Steady throughput | 16.45 steps/s over steps 6,000-10,000 |
| Final train loss | 0.5514 |
| Grad norm | mean 1.0662, max 3.1205, non-finite 3 |
| Clip fraction | 0.1925 |
| Param delta norm | 51.3061 |
| Peak VRAM | 261.9 MB |
| Total wall, all attempts | 1,927 s |

Coverage rule: one pass, deterministic 512-row chunk order, no mid-pass
reshuffle. The crash checkpoint restores the saved pass index and skips
already-consumed batches. The aborted attempts therefore did not re-train on
earlier rows; they only re-read them while skipping to the saved position.

The first three attempts were stopped by a speed-gate implementation bug. The
gate measured the 6,000-10,000 window at 16.45 steps/s, but then started a new
one-step window and aborted on a single 7.98 steps/s outlier at step 11,224.
The gate now runs once. Fix commit `463ac19`. The run resumed from the latest
crash checkpoint and finished normally.

Probe CE (20,000 rows): baseline 1.443943; 5k 1.446063; 10k 1.441734;
15k 1.443542. Final checkpoint: `model_data/full3_iter1.pth.tar`, sha256
`40c6034a8ae8e9282641a0509aa3fb3828f22de01ba5d7f8cd02ff36d9e5b585`.
Sidecar sha256 `7bbe67cadda0d6af820f2f93ef479b7c104c90ce02019529d3f19601a523501d`.

## Evaluation against full2

All rows. CE is decision-masked policy CE; top-1/top-5 exclude rows with one
legal move.

| Set | full3 CE | full2 CE | delta | full3 top-1 | full2 top-1 | full3 top-5 | full3 value CE | legal mass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| validation | 1.429164 | 1.432564 | -0.003399 | 0.514646 | 0.513117 | 0.835756 | 0.698219 | 0.996521 |
| account_validation | 1.434845 | 1.438026 | -0.003181 | 0.513932 | 0.512346 | 0.831065 | 0.697480 | 0.996597 |
| both_heldout | 1.446096 | 1.454869 | -0.008773 | 0.512077 | 0.503140 | 0.832151 | 0.774125 | 0.996882 |
| api_exact | 1.470608 | 1.464660 | +0.005948 | 0.505087 | 0.508445 | 0.835248 | 0.720346 | 0.995754 |
| api_casefold | 1.502573 | 1.493861 | +0.008712 | 0.494045 | 0.497135 | 0.826824 | 0.715817 | 0.995778 |
| top_mover | 1.416488 | 1.414562 | +0.001926 | 0.521048 | 0.521972 | 0.849607 | 0.682113 | 0.995774 |

Full3 improves the three validation-like sets and regresses the two API sets
and top_mover. Legal mass is stable. The largest gain is `both_heldout`
(-0.008773).

King-promotion rows show a clear regression in top-1:

| Set | full3 king rows | full3 king top-1 | full2 king top-1 |
|---|---:|---:|---:|
| validation | 3,553 | 0.575288 | 0.668731 |
| account_validation | 2,006 | 0.588734 | 0.669492 |
| both_heldout | 42 | 0.476190 | 0.500000 |
| api_exact | 996 | 0.604418 | 0.700803 |
| api_casefold | 3,122 | 0.599616 | 0.687700 |
| top_mover | 1,423 | 0.585383 | 0.671820 |

This regression is not caused by different row sets; the king-row counts are
identical. Value CE improves on the validation-like sets but worsens on the
API and top_mover sets.

Evaluation artifact: `diagnostics/logs/full_run3_eval.json`, sha256
`d991c730614732bb19c24536799f2a03edb47fb0882001db066d6ed912003916`.
Wall: 421.1 s for full3, 400.1 s for full2.

## Arena

Default arena: 150 seeded 8-ply validation openings, both colours, 400 reads,
4 workers, 300 games per pairing.

| Pairing | W/D/L | Score | Pair Elo | 95% CI | SPRT |
|---|---|---:|---:|---|---|
| full3 - full2 | 140/34/126 | 0.5233 | +16.2 | -39.2 to +71.7 | inconclusive, LLR +0.243 |
| full3 - iter236 | 195/27/78 | 0.6950 | +143.1 | +83.0 to +203.2 | inconclusive, LLR +2.615 |

Total 600 games in 1,068.4 s (2,022 games/h). Artifacts:

- `diagnostics/logs/arena_full3_vs_full2.json`, sha256
  `b30606f86d52a14bef4281424f33525db39d03fa17e0df0655380a3ca35395f5`
- `diagnostics/logs/arena_full3_vs_iter236.json`, sha256
  `1b652c2cb341eac64f213c4ddbce26d15c728b954909ce0dabae3c3e168730ff`

Bradley-Terry fit anchored at full2 = 0:

| Model | Games | W/D/L | Score | Elo | 95% CI |
|---|---:|---|---:|---:|---|
| full2 | 300 | 126/34/140 | 0.4767 | 0 | anchor |
| full3 | 600 | 335/61/204 | 0.6092 | +16.2 | -22.0 to +50.1 |
| iter236 | 300 | 78/27/195 | 0.3050 | -126.8 | -179.5 to -71.5 |

Combined artifact: `diagnostics/logs/arena_full3_tournament.json`, sha256
`961986c222a12680a3d562b33b05bb2b31d7b97dbf80035bfca812fc3c15aed5`.

### Games with no king promotion available

324 of 600 games. Pair scores: full3-full2 76/16/62 (0.5455);
full3-iter236 121/8/41 (0.7353).

| Model | Games | W/D/L | Score | Elo | 95% CI |
|---|---:|---|---:|---:|---|
| full2 | 154 | 62/16/76 | 0.4545 | 0 | anchor |
| full3 | 324 | 197/24/103 | 0.6451 | +31.7 | -22.3 to +87.1 |
| iter236 | 170 | 41/8/121 | 0.2647 | -145.8 | -230.7 to -71.4 |

Unlike full2, full3 does not lose Elo when king promotion is unavailable; the
point estimate is positive, though the CI includes zero. The all-game gain is
smaller than the restricted gain, so the king lines dilute rather than drive
it. King-played games score 0.5143 against full2 and 0.6667 against iter236;
king-available games score 0.5000 and 0.6423.

## Coverage of full2 rows

Full2 ran one pass of 51,000 batches (13,056,000 of 13,102,897 rows) with no
restarts. Training-consumed coverage:

| Times seen | Rows | Share |
|---:|---:|---:|
| 0 | 46,897 | 0.358% |
| 1 | 13,056,000 | 99.642% |
| 2 | 0 | 0% |
| 3+ | 0 | 0% |

Artifact: `diagnostics/logs/full2_coverage_hist.json`, sha256
`ba20cec00852fd401848890fb7e94a1fcd2ae13bcae14399dc5ef2b275ea65bc`.
This is a deterministic sampler replay of consumed batches, not a measured
per-row counter.

## Conclusion

Full3 lowers decision-masked CE on the validation-like sets but raises it on
the API sets and top_mover, and it sharply lowers king-promotion top-1. In the
arena it is +16 Elo over full2 (CI crosses zero) and +143 over iter236. When
king promotion is unavailable it is +31.7 Elo over full2, so the small CE gain
does carry into no-king play, but not strongly enough to separate from zero.
SPRT remains inconclusive and iter236 remains the production checkpoint.
