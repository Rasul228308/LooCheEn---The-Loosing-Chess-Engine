# Full run 4 report

Status: complete 2026-11-25. Training, evaluation and the default arena are
done. No promotion, no production pointer change, no push.

## Scope

Full4 continues the chain after full3: one pass over the newly built regular
P1 months 2026-04, 2026-05 and 2026-06, starting from the full3 final
checkpoint and its optimizer sidecar. The pool is regular P1 only; it does not
include any top-mover stratum.

| Month | Games | Shard rows |
|---|---:|---:|
| 2026-04 | 90,882 | 4,475,474 |
| 2026-05 | 91,469 | 4,518,442 |
| 2026-06 | 90,951 | 4,478,928 |
| **Total** | **273,302** | **13,472,844** |

| Item | Value |
|---|---:|
| Pool rows | 13,472,844 |
| Steps | 52,000 |
| Samples | 13,312,000 |
| One-pass share | 98.81% |

`floor(13,472,844 / 256 / 1000) * 1000` = **52,000 steps**.

## Pre-flight evidence

- Base: `model_data/full3_iter1.pth.tar`, 11,051,475 bytes, sha256
  `40c6034a8ae8e9282641a0509aa3fb3828f22de01ba5d7f8cd02ff36d9e5b585`.
- Optimizer sidecar: `model_data/full3_iter1.pth.tar.resume.pt`, sha256
  `7bbe67cadda0d6af820f2f93ef479b7c104c90ce02019529d3f19601a523501d`,
  `optimizer_steps=17000`, 98 optimizer tensors.
- 2026-04..2026-06 were built sequentially after full3. Parse, select, build,
  postfilter, shards and top-mover mask all returned 0. Build status reached
  `ALL DONE` at 2026-11-25T10:48:44.
- Pool gates: report, verification and shard rows agree for every month;
  duplicate legal rows 0; top-mover rows 0; API/held-out/bot/frozen gates
  clean; pairwise gid overlaps 0. Artifact:
  `diagnostics/logs/p4_integrity_gates_full4.json`.
- Pool dry run: 13,472,844 rows, shard rows exact, eight sample batches, RSS
  919 MB. Artifact: `diagnostics/logs/full_run4_dryrun.log`.
- Entry probe: CE **1.441633**, delta **-0.001909** from the full3 final probe
  1.443542, inside the allowed +/-0.003.
- Disk: `/mnt/c` had 91 GB free at launch, above the 25 GB floor. No builders
  were live during training because the build queue had already finished.

## Training

- One pass, block-shuffle sampler, uniform per chunk, no mid-pass reshuffle.
  The run completed on the first attempt and needed no restart.
- Batch 256, AMP, clip 1.0, `legal_mass_lambda=1.0`, multiplier 1.0.
- LR 3e-4 constant; no new warmup. Optimizer and scaler restored from the
  full3 sidecar; scheduler deliberately not restored.
- 52,000 optimizer steps, 13,312,000 samples, 52,628 batches per pass.
- Train loop 3,194.229 s (53.2 min), **16.279 steps/s**, 4,167.5 samples/s.
- Final loss 0.5618; grad-norm mean 1.0831, max 5.2291, 20 non-finite;
  clip fraction 0.5862; AMP skips 20; parameter delta norm 86.8354.
- Peak VRAM 261.9 MB.
- D3 probe (20,000 fixed validation rows), baseline 1.441633:

| Step | Probe CE |
|---:|---:|
| 5,000 | 1.438623 |
| 10,000 | 1.434585 |
| 15,000 | 1.438876 |
| 20,000 | 1.436821 |
| 25,000 | 1.433100 |
| 30,000 | 1.436229 |
| 35,000 | 1.432419 |
| 40,000 | 1.439156 |
| 45,000 | 1.427313 |
| 50,000 | 1.432668 |

Every probe stayed below the step-0 baseline, so neither probe abort rule
fired. The 6k-10k throughput floor of 8 steps/s passed.

Checkpoints: 10k, 20k, 30k, 40k, 50k milestones, final and sidecar.
Final: `model_data/full4_iter1.pth.tar`, 11,051,475 bytes, sha256
`f0f958a1bcd0115ffb352750fd7b6f260c096905e993c06edd1e9e9aea502721`.
Sidecar: sha256
`e375d9040281fba8b045333caa5a32600fee66b5aa860ff8a58b3e353ef214be`,
`optimizer_steps=52000`.
Driver status: `full4: COMPLETE`, attempt 1 exit 0.

## Evaluation against full3

All rows. CE is decision-masked policy CE; top-1/top-5 exclude rows with one
legal move.

| Set | full4 CE | full3 CE | delta | full4 top-1 | full3 top-1 | full4 top-5 | full4 value CE | legal mass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| validation | 1.425459 | 1.429164 | -0.003705 | 0.515068 | 0.514646 | 0.840714 | 0.706087 | 0.996677 |
| account_validation | 1.432778 | 1.434845 | -0.002067 | 0.514264 | 0.513932 | 0.836738 | 0.705978 | 0.996756 |
| both_heldout | 1.442768 | 1.446096 | -0.003328 | 0.504589 | 0.512077 | 0.837217 | 0.789935 | 0.996868 |
| api_exact | 1.474910 | 1.470608 | +0.004302 | 0.503405 | 0.505087 | 0.838489 | 0.736533 | 0.995857 |
| api_casefold | 1.503824 | 1.502573 | +0.001251 | 0.492136 | 0.494045 | 0.832123 | 0.727279 | 0.995918 |
| top_mover | 1.422635 | 1.416488 | +0.006147 | 0.517379 | 0.521048 | 0.848338 | 0.690046 | 0.995846 |

Full4 improves CE on the three validation-like sets and regresses the two API
sets and top_mover, the same direction as full3. Top-1 improves on validation
and account, but falls on both_heldout and the API/top_mover sets. Top-5
improves on every set. Legal mass remains stable.

King-promotion rows (row counts unchanged):

| Set | King rows | full4 king top-1 | full3 king top-1 |
|---|---:|---:|---:|
| validation | 3,553 | 0.582043 | 0.575288 |
| account_validation | 2,006 | 0.589731 | 0.588734 |
| both_heldout | 42 | 0.547619 | 0.476190 |
| api_exact | 996 | 0.633534 | 0.604418 |
| api_casefold | 3,122 | 0.623639 | 0.599616 |
| top_mover | 1,423 | 0.595924 | 0.585383 |

Unlike full3, full4 raises king-promotion top-1 on every set. Value CE
worsens on every set.

Evaluation artifact: `diagnostics/logs/full_run4_eval.json`, sha256
`1934ad26308f518abe9744b2d027130383260700ce1f96cb5f9c576b0e2cf183`.
Wall: 568.4 s for full4, 685.0 s for full3.

## Arena

Default arena: 150 seeded 8-ply validation openings, both colours, 400 reads,
4 workers, 300 games per pairing.

| Pairing | W/D/L | Score | Pair Elo | 95% CI | SPRT |
|---|---|---:|---:|---|---|
| full4 - full3 | 138/42/120 | 0.5300 | +20.9 | -34.6 to +76.3 | inconclusive, LLR +0.335 |
| full4 - iter236 | 217/20/63 | 0.7567 | +197.1 | +132.7 to +261.5 | accept H1, LLR +3.466 |

Total 600 games in 1,036.3 s (2,084 games/h). Artifacts:

- `diagnostics/logs/arena_full4_vs_full3.json`, sha256
  `21a9e450267c87126a0dfe42588714b84798f6ae68ff3058b76298152bc4ba0c`
- `diagnostics/logs/arena_full4_vs_iter236.json`, sha256
  `50ab1b8c23ca3483595500842d8df370ca9154ae28cb44861962f34d1fc9289c`

Bradley-Terry fit anchored at full3 = 0:

| Model | Games | W/D/L | Score | Elo | 95% CI |
|---|---:|---|---:|---:|---|
| full3 | 300 | 120/42/138 | 0.4700 | 0 | anchor |
| full4 | 600 | 355/62/183 | 0.6433 | +20.9 | -16.2 to +56.1 |
| iter236 | 300 | 63/20/217 | 0.2433 | -176.2 | -233.8 to -120.6 |

Combined artifact: `diagnostics/logs/arena_full4_tournament.json`, sha256
`2d757311693cdf360576ded6f953f472bb9bf769fee9091b70ca28e2f135890a`.

### Games with no king promotion available

349 of 600 games. Pair scores: full4-full3 81/19/70 (0.5324);
full4-iter236 137/9/33 (0.7905).

| Model | Games | W/D/L | Score | Elo | 95% CI |
|---|---:|---|---:|---:|---|
| full3 | 170 | 70/19/81 | 0.4676 | 0 | anchor |
| full4 | 349 | 218/28/103 | 0.6648 | +22.5 | -27.3 to +72.5 |
| iter236 | 179 | 33/9/137 | 0.2095 | -208.2 | -297.4 to -131.8 |

The no-king point estimate is positive, slightly above the all-game estimate,
but its CI crosses zero. King-played games score 0.4623 against full3 and
0.8182 against iter236; king-available games score 0.5269 and 0.7066.

Restricted artifact:
`diagnostics/logs/arena_full4_tournament_restricted.json`, sha256
`038cb8e347af7038b7caf72dc2d46ea8e91788931b400dfa13557fde90e3e95b`.

## Coverage of full3 rows

Full3 ran one pass of 17,000 batches (4,352,000 of 4,512,421 rows) with no
restarts. Training-consumed coverage:

| Times seen | Rows | Share |
|---:|---:|---:|
| 0 | 160,421 | 3.555% |
| 1 | 4,352,000 | 96.445% |
| 2 | 0 | 0% |
| 3+ | 0 | 0% |

Artifact: `diagnostics/logs/full3_coverage_hist.json`, sha256
`d0f89a9505b187b4550ed4d38ffa98487973ca5769a541872f02fd8ed9ce2f06`.
This is a deterministic prefix count over consumed batches, not a measured
per-row counter.

## Conclusion

Full4 lowers decision-masked CE on the three validation-like sets but raises it
on the API sets and top_mover. It recovers the king-promotion top-1 regression
that full3 had and raises top-5 on every set. In the arena it is +20.9 Elo over
full3 (CI crosses zero) and +197.1 over iter236, the first pairing in this
chain to cross the SPRT H1 boundary. When king promotion is unavailable it is
+22.5 Elo over full3, with a CI that includes zero: the small CE gain carries
into no-king play in point estimate, but not conclusively. Iter236 remains the
production checkpoint; no promotion or pointer change was made.
