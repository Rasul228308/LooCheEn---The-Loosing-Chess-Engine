# AGENT_STATE (single source of resumable state)

Updated: 2026-11-30. Git root: `/home/youpiter/work/betachess`.
This file replaces long chat memory. Update it at the end of every phase.

## Current phase
- Phase 0 (opencode setup slim): DONE, commits `aa248de`, `7ec97fd`.
- Phase 1 (re-verify facts): DONE; corrections applied 2026-11-22.
- Nav cleanup Steps 0-3 DONE; tag `pre-nav-cleanup`=`7ec97fd`, commit `29ed202`, 0 candidates, D-NAV1 proposed. Step 4 gate: `APPROVE MERGE <id>`.
- Phase 2 (decision sheet): DONE 2026-11-22. D1-D15 approved/amended/deferred (table below); no code implemented, no run.
- Phase 3 (pool audit + fill plan): AUDIT DONE 2026-11-22; docs-only commit.
- Phase 4 (P3 shard build): IN PROGRESS 2026-11-22. 2025-11 DONE (train-only, hvb flag ON); 10 months pending. No training.
  Build gate: wait for exact phrase `APPROVE BUILD <months>`.
  Download gate still closed: wait for exact phrase `APPROVE DOWNLOADS <months>`.
- Phase 5 (T1 lazy memmap loader + guard): DONE 2026-11-22, commits `207eaba`, `4094a08`, `fc26d68`, `b4df5aa`.
  T1 loader measurement repeated; T3 top-account design read-only. No training.
- Phase 6 (T3 top stratum + pilot pools): DONE 2026-11-22, no training.
  Top stratum 2025-11 + 2026-10 built: 13,671 games / 670,447 pre-postfilter rows
  (T3 exact), 5,822 frozen rows dropped -> 664,625 rows, 336,569 top-mover rows.
  Mask sidecar `top_mover_mask.u8`. API-gid eval shards 1,154,254 rows + `EVAL_ONLY.json`.
  Integrity PASS (0 dup legal, 0 API overlap, 0 held-out leak, 0 bots, 0 gid overlap
  with the regular pools, rows == manifest == JSONL == mask). Dry run 9,046,437 rows,
  70,000 steps, 32.6 batches/s, RSS peak 22.2 GB, PSS peak 12.1 GB.
  Later approved and executed as Phase 7 (smoke, pilot A/B, eval).
- Phase 7 (pilot smoke + A/B + eval): DONE 2026-11-22. Smoke/resume passed;
  pilots A (x1.0) and B (x2.0) ran 70,000 steps each from iter235. Pre-registered
  rule outcome TIE; keep x1.0. Report `docs/PILOT_AB_REPORT.md`.
- Phase 8 (capped parse optimization): DONE 2026-11-22, profiling/prototype only.
  Header-first exact on P1 selection and 5k byte-identical subset; parser gain
  1.66x, end-to-end ~1.31x, below the 2x stop-loss. **Keep current parser.**
  Report `docs/PHASE4_PARSE_OPTIMIZATION.md`.
- Phase 9 (casefold accounts + top stratum v2): IN PROGRESS 2026-11-23.
  Step A commits `118dfeb`, `b2c484f`, `c2fb9d1`, `a17bd0d`; Step B v2 built
  18,361 games / 890,074 rows / 474,463 top-mover rows, all integrity gates PASS.
  No training. Steps C-G in progress.
- Training executed: Phase 7 smoke and pilot A/B, full1, full2, full3 and full4.
  Full4 is complete 2026-11-25. No other training is approved.

## Hard-rule reminders
A1 no run/push/delete/promotion without written approval. A2 files stay in repo. A3
do-not-touch: `tools/diagnostics_orchestrator.py`, its tests,
`docs/diagnostics_orchestrator_gaps.md`, `config.py`, `tools/README.md`.
A10 never move/overwrite iter235, iter1/2/3, production iter236.

## Decisions register (user-approved 2026-11-22 unless noted)

| ID | Decision | Approved value | Status |
|----|----------|----------------|--------|
| D1 | legal_mass_lambda | 1.0 (sweep mass 0.99572, masked CE 1.07550) | approved |
| D2 | row split / no validation | train_fraction 1.0, no early stop/EMA/best-val, save last, test steps `ceil(rows/256)`; validation 680,951 rows stays held out, not merged | approved |
| D3 | tripwire + probe | 20,000 seeded decision rows from validation every 5,000 steps; log-only; abort only NaN loss or probe CE > step-0 at 2 consecutive probes after step 5,000 | approved |
| D4 | non-finite grads | finite-only mean/max + separate non-finite count (`trainer.py:1410,1430-1438`); add test only | approved |
| D5a | CUDA RNG restore | fixed in `0f3543d`; add regression test | approved |
| D5b | sampler position restore | sampler_position is still None; no approved change | deferred |
| D5c | resume sidecar | save optimizer + GradScaler + scheduler + sampler position in sidecar next to checkpoint; model checkpoint format unchanged | approved |
| D6 | pool sampling | memmap all train shards, uniform without replacement, seed = base + pass, 2 passes, NO board-key cap | amended, approved |
| D7 | optimiser | LR 3e-4 constant after one 250-step warmup, AdamW wd 0.01, clip 1.0, batch 256, AMP | approved |
| D8 | run length | `steps = floor(2*pool_rows/256/1000)*1000`; P1 = 30,000 | amended, approved |
| D9 | arena/SPRT | keep H0=0, H1=8 Elo, alpha=beta=0.05; add LLR with stated H1, Wilson CI over opening pairs, independence note | approved |
| D10 | tests | fix only the 4 `test_models` log-prob assertions | approved |
| D11 | delete 7 root scripts | before deletion commit them to git; compare a 2,000-game rebuild, not full P1 | deferred |
| D12 | pool tier | A = P1, B = P1 + verified months, C = 12 months; largest with >=20 GB host free | proposed: tier C (see audit) |
| D13 | download verification | `zstd -t` or python zstandard streaming + HTTP Content-Length == size + own sha256 | approved |
| D14 | rating rule | reuse P1 selector; NEW months add a proposed flag excluding human-vs-bot games from the human pool, written to separate manifest | amended, approved |
| D15 | production guard | test that human checkpoint names never appear in production `model_data/`; human outputs stay in `diagnostics/human_only_run/model_data/` | approved |

No decision is approved unless the user wrote it. Silence is not approval.

## Artifact register

Phase 0 measurements: fixed instruction blobs 8,057 B + tool catalog 5,434 B +
skills 1,720 B + global AGENTS.md 414 B + env 285 B (all token estimates
`unverified`; bytes exact, `diagnostics/logs/p0_blobs.log`). opencode v2.2.5,
no MCP servers; plugins opencode-dcp 3.2.0, orchestration-guard, rtk.

Phase 1 checkpoints (`diagnostics/logs/p1_1_hash.log`):

| File | Bytes | sha256 (short) |
|---|---|---|
| `model_data/current_net_b8c128_iter235.pth.tar` | 11,054,055 | `b20d78c14799cdb3...a49d88` |
| `model_data/current_net_b8c128_iter236.pth.tar` | 11,054,055 | `ed1a4c6447b76338...4398b` |
| `diagnostics/human_only_run/model_data/current_net_b8c128_iter1.pth.tar` | 11,053,775 | `2c3ce6e3951876cd...b932` |
| `..._iter2.pth.tar` | 11,053,775 | `79b18641714b8731...bfbd` |
| `..._iter3.pth.tar` | 11,053,775 | `cd47a2ba415bf71c...0597` |

Phase 1 approved corrections (2026-11-22):
- iter235/iter236 carry no `encoding_version` key (unstamped); not v1. Loader tolerates absent tag (`checkpoint.py:267-276`); it prints a pre-king-promotion warning, loads, re-saves tagged.
- Selector is explicit iteration (`tools/checkpoint_util.py:24-38`, `pipeline.py:645`). Highest-iter glob only in `_resolve_pinned_baseline()` (`pipeline.py:600-640`) -> iter236.
- AMP skipped steps: iter1=4, iter2=5, iter3=1; aborted iter3 attempt had 2.
- SPRT H0=0, H1=8, alpha=beta=0.05: LLR 2.3877 correct; "~9.6" assumed H1=0.55 and does not apply.
- Resume replay skip cost ~2.6 s est. (0.503 ms/batch x 5,170); "~6 min" unverified.
- `peak_vram_mb` = `max_memory_allocated()` 259.9 MB; 8 GB is device total, not usage.
- A10 text already correct (iter235 11,054,055 B; 11,053,775 B is iter1/2/3). COVERAGE row H fixed in `c12275e`.

## Phase 3 audit (2026-11-22, read-only)

Raw dumps: 12/12 PASS D13 (`diagnostics/logs/p3_verify_existing2.log`). All
sizes equal HTTP Content-Length (`p3_head_sizes.log`); own sha256 in
`p3_verify_existing.log`; 1,020,194,138 B total. 4,737,037 `[Event ` blocks;
4,737,025 parsed games with movetext (12 zero-move games). 2026-11 dir empty,
no dump (HEAD 146 B) -> outside P3. Earlier "2025-11/12 missing" was true at
00:05 on 2026-11-21; files landed 00:35:46 / 00:38:56.
`zstd` CLI is not installed; verification used python `compression.zstd`
streaming (allowed by D13). Full per-month counts:
`diagnostics/logs/p3_dryrun_all.json`.

Pool: `prepared/monthly_p1_2026-10_optionB/`, split dirs
`{train,validation,account_validation,both_heldout}_shards_u8` (8 arrays + 2
JSON). Rows 3,866,847 / 680,951 / 410,311 / 6,121 = 4,964,230. 1,131.0 B/row
(train). Manifests/sidecars verified (`57e59610...`, `feb318d2...`, `051fc035...`,
`5fd80574...`, `c9d2531a...`). Integrity recheck: 0 duplicate legal indices,
0 zero-legal rows. `lr_shards_u8` = 153,600-row LR subset, version 1.
`pool{,_v2,_v3,_v4}` are 120k-row sampling simulations over prepared v1/v2
(8,397 / 19,474 games), status READY_FOR_SMOKE_APPROVAL; not the game pool.

Bot checks (`p3_bot_checks.log`): 0 bot-mover rows in any split (human movers
only by construction). Human-vs-bot games 771: train 126 g / 2,725 r,
validation 21 / 515, account_validation 624 / 17,453, both_heldout 0. Nine bot
accounts: CatNail 630 g (rows 17,543, median rating 1962), anti-bot 99 (2,317,
2316), RaspFish 16 (295, 2852), NilatacBot 10 (204, 2139),
StockfishLowDepth 10 (227, 1383), Bottios 2 (45, 2007),
Harakternyk 2 (36, 1727), antikairos 1 (19, 1725), colinbot 1 (7, 2543).
Held-out: NehaBetea 598 g / 16,840 r, Sweetfighter1 26 / 613 (= 624 / 17,453).
Human mover rating <1500 in 69/771 hvb games (8.95%, min 1192) -> average-rating
leak is real. Shards store no game_id; JSONL does (row order preserved).

Dry run (P1 selector reused per month, caps 50,000/36,293/13,707; rows = human
plies capped 120, pre-frozen): 11 new months -> 1,100,000 selected, 1,006,201
train games, 50,006,528 rows. 2026-10 P1 train = 3,866,847. All three caps bind
in every new month; 2026-10 top band is 109 short. Cross-month duplicate gids 0.
Human-vs-bot accepted 15,563 over 12 months; new-month flag drops them before
the cap. Per month: ~4.5M rows, ~5.1 GB shards, 16-20 s dry run.

Tier table (BPR 1,131.03 B/row, 41.5 ms/step, 2 passes = each row 2x):
- A = P1: 3,866,847 rows, 30,000 steps, 0.35 h, 4.4 GB.
- B = P1 + months verified at audit start (2026-10 only) = A; with all 12 now
  verified, B = C.
- C = 12 months: 53,873,375 rows pre-frozen (53,550,135 after 0.600%
  first-month measured drop; P1 measured 0.494%), 420,000 steps (418,000),
  4.84 h (4.82 h), 60.9 GB (60.6 GB) shards + ~4.9 GB JSONL. Repo fs
  `/dev/sdd` 917G free; host `/mnt/c` 89G free. Recommendation: C. Full-P3
  frozen drop still an estimate -> unverified.

Download plan (not executed): months to fetch = NONE (all 12 verified).
URL pattern `https://database.lichess.org/antichess/lichess_db_antichess_rated_YYYY-MM.pgn.zst`,
sequential `curl -C - --fail`, expected total 0 GB. 2026-11 has no dump yet.

New-month exclusions, all enforced by the same selector pass: P1 TimeControl
admission (bullet/blitz by initial+40*inc), average rating >=1500, no
bot-vs-bot (title BOT; builder also checks `variantsbot`/`torombot`/`anti-bot`),
human-vs-bot excluded by the D14 flag, held-out accounts (bucket 0/20) dropped
from train, new months train-only, API set (22,846 IDs + 50 accounts) and P1
gids dropped, cross-month gid dedupe, encoding v1. Planned tests after any
build: 0 duplicate legal indices, rows == manifest, held-out leakage 0,
API/P1 overlap 0.

Phase 1 details retained: lambda sweep on 680,951 val rows, lambda=1.0 mass
0.99572 / masked CE 1.07550 vs 0.1 CE 1.07364 (delta 0.00186). Grad norm NaN
iter1/2, finite iter3 (0.7319/2.7127), iter3 nonfinite=1. Crash save cadence
500 steps; resume replays by `continue` (`trainer.py:708-712`). iter1-3 JSON
16:58/17:10/17:25 on 2026-11-21 used working-tree code; log_softmax change in
`0f3543d` 22:19. Arena 200 games/49 openings, score 153 (0.765), Wilson
[0.7016,0.8184], LLR 2.3877 inconclusive. Tests 13 failed/568 passed/10
skipped: 4 test_models (D10), 2 test_columnar, 3 test_p3a + 2 test_phase26
(missing datasets), 1 keep_split (Windows path), 1 storage_sync string.

## P3 build 2025-11 (2026-11-22, completed)

First new-month build, train-only. Selector D14 flag ON, P1/API dedupe,
held-out accounts dropped after cap. Logs `p4_select_2025-11.log`,
`p4_build_2025-11.log`, `p4_postfilter_2025-11.log`,
`p4_jsonl_checks_2025-11.log`, `p4_verify_shards_2025-11.log`,
`p4_dup_legal_2025-11.log`, `p4_shards_2025-11.log`.
- accepted 268,878; hvb excluded from pool 2,085; API excluded 8,219; P1 dedupe
  0; held-out dropped 9,025; selected 90,975 (50,000/36,293/13,707).
- build 90,893 games (82 zero-human-row games) / 4,542,236 pre-frozen rows in
  26m28s; postfilter dropped 27,271 frozen rows (0.600%; 26,919 games touched)
  -> 4,514,965 rows in 2m42s, peak RSS 701 MB.
- shards `train_shards_u8`: 5,107,122,124 B apparent (5.3G allocated);
  4,514,965 rows, seen 4,514,965, illegal 0, all_zero 0; 17m55s, peak RSS
  5.30 GiB. `verify_shards_p1.py`: PASS, 2,000-row byte-exact sample.
- integrity PASS: 0 duplicate legal indices (44,107,772 legal entries); rows ==
  build report == JSONL == shard manifest; held-out 0; API/P1 overlap 0; bot
  rows 0.
- output dir 5,591,878,725 B apparent. Host `/mnt/c` 89G free before/after
  (floor 25G); repo fs `/dev/sdd` 917G free.

## T1 loader + T3 top-account design (2026-11-22, read-only measurement)

T1 commits `207eaba` (D10), `4094a08` (D15), `fc26d68` (lazy trainer/D2/D3/D6/D4/D5c),
`b4df5aa` (docs). Tests 26 passed, log `diagnostics/logs/t1_tests_final.log`.

Lazy memmap loader, spawn/2 workers, 2,000 batches:
| pool | rows | batches/s | peak RSS sum | peak PSS sum | main RSS | MemAvailable min |
|---|---|---|---|---|---|---|
| P1 | 3,866,847 | 33.175 | 10,929.4 MB | 5,986.4 MB | 772.6 MB | 22.22 GB |
| P1+2025-11 | 8,381,812 | 30.037 | 21,304.5 MB | 11,489.9 MB | 922.8 MB | 21.77 GB |

Logs `t1_p1_lazy_2000.log`, `t1_p1m11_lazy_2000.log`. Slope ESTIMATE 2.298 KB/row RSS
-> 125.9 GB at 53.9M; 1.219 KB/row PSS -> 67.0 GB; extrapolation unverified.
Main process holds no corpus; worker PSS is mostly file-backed page cache.

T3 read-only: `diagnostics/t3_top_accounts.py`, log `t3_top_accounts.log`, JSON
`t3_top_accounts.json`. All 12 dumps parsed; manual ply count exact vs 2025-11 meta.
12-month top stratum: 105,597 games / 5,255,287 rows / 2,672,991 top-mover rows.
P1+2025-11: 13,671 / 670,447 / 338,571. Weighted policy-weight share of top-mover
rows at x1.0/1.5/2.0: P1+2025-11 4.6824/6.8630/8.9460%; 12-month
5.9429/8.6571/11.2191% (weight proxy, not measured CE). Shards store no gid,
account or rating per row; attach x1.5 via sidecar row mask/multiplier.
Proposed: new builds exclude API gids only, keep held-out bucket rule, top games
outside band caps. All proposed entries recorded in `NUMERICAL_DECISIONS.md`.

## Phase 7 pilot A/B (2026-11-22)

Smoke 600 steps and 500 -> 1,000 resume test passed. Pilots used iter235
(`b20d78c1...a49d88`) over 9,046,437 rows, batch 256, 2 passes, seed 235,
LR 3e-4, 70,000 steps. A x1.0: sha256 `b2af8d52...62de66`, 7,148 s. B x2.0:
sha256 `268ac079...e79af3`, 3,580 s. Both no NaN; probe CE A 1.513630,
B 1.516825 (base 2.381924). Milestones 60k/65k/70k under each `model_data/`.

Eval (`diagnostics/logs/pilot_eval_full.json`) primary API top-mover decision
CE: A 1.559690, B 1.559653 (B gain 0.000037); B 60k/65k/70k spread 0.016765;
validation guard +0.002298 (passes). Rule result TIE -> keep
`top_mover_multiplier=1.0`. No promotion. Details `docs/PILOT_AB_REPORT.md`.
Erratum 2026-11-23: exact-case mask matched 17/50 accounts; corrected
casefold eval gives primary A 1.590283 / B 1.590279, still TIE, keep 1.0.
Historical top mask was at pool root, not the shard dir; pilot B's multiplier
did not reach those rows. V2 sidecars are beside shards.

## Phase 8 capped parse optimization (2026-11-22)

Caps: 120 min agent wall, every command under `timeout 900`, no full-month
build, no downloads, no deletions. Profiled first 20,000 blocks of 2025-11
(`phase4_profile_20000.log`, `phase4_profile.prof`) and prototyped header-first
routing in scratch `diagnostics/p4_header_first.py`.

P1 selection reproduced exactly: 2026-10 99,969 with gid hash
`433092b1428908d1...172d90a`; 2025-11 90,975 with hash
`12b725dbce6fcb3e...7eec63`. A 5,000-block 2025-11 subset produced
byte-identical four gzip outputs (1,538 games / 75,511 rows), 62.139 s -> 37.417 s
(1.661x). Full 4,964,230-row P1 rebuild was not run under the cap.

Stop-loss reached: 1.66x parser, about 1.31x including the unchanged 17m55s shard
step, both below 2x. Current parser kept; no shard or production data changed.
Details `docs/PHASE4_PARSE_OPTIMIZATION.md`.

## Phase 9 casefold accounts + top stratum v2 (2026-11-23)

Step A: `tools/human_preflight/monthly/account_norm.py` (`normalize_account`,
`normalize_accounts`, `account_in`; `casefold()` unless `legacy_exact`). Used by
`p1_select.py` and `build_top_stratum.py` (selection + `--mask-only`). New
`--legacy-exact-accounts` defaults OFF. Tests: `tests/test_account_casefold.py`,
`tests/test_top_stratum_casefold.py`. Legacy reproduces 13,671 top games and P1
hashes `433092b1...172d90a` / `12b725db...7eec63`; bucket case variants equal.

Step B: `prepared/top_stratum_v2_2025-11_2026-10_casefold/`
- casefold top games before regular-pool dedupe: 29,149; excluded P1/M11
  regular-pool gids: 10,788 -> 18,361 games (18,329 distinct).
- 890,074 rows after 7,103 frozen-eval rows dropped; 474,463 top-mover rows.
- Shards `train_shards_u8/`; mask at pool root and beside shards.
- Masks beside shards: P1 3,866,847 rows / 83,824 top; 2025-11 4,514,965 /
  192,729; API eval 1,154,254 / 699,231 (matches `pilot_eval.py` casefold).
- Gates PASS: 0 duplicate legal indices; rows == manifest == JSONL == mask;
  all gid overlaps 0 (top/P1/M11/API/validation); 0 held-out; 0 bot.
- Old `top_stratum_2025-11_2026-10/` marked `SUPERSEDED.json`; not deleted.
- Logs `diagnostics/logs/top_stratum_v2_build.log`, `top_stratum_v2_shards.log`,
  `top_v2_integrity.log`, `top_mask_{v2,p1,m11,api}.log`.

Step D: `trainer.py` log-only throughput warning (rolling 100-step rate below
60% of the first 1,000-step median; at most once per 1,000 steps) and an
`nvidia-smi` util/clock/temp/power line every 5,000 steps. No abort.

Step E: `build_monthly_p1.py` now defaults to header-first selection: headers
pick selected gids and movetext is parsed only for those games;
`--legacy-parser` restores the full `chess.pgn` scan of every block. API
account matching uses the casefold helper; `--legacy-exact-accounts` keeps the
historical exact comparison. Exactness gates in legacy-exact mode reproduce
2026-10 99,969 / `433092b1...172d90a` and 2025-11 90,975 /
`12b725db...7eec63`; 5k parser outputs are byte-identical (1.69x / 1.39x).
Per-month 20k-block guard, both casefold: 2026-10 13,849 selected gids
identical (`36556988...bcf080`), 2025-11 13,089 identical
(`f4909e4e...100437`), zero missing/extra. Logs
`diagnostics/logs/p4_guard_2026-10.log`, `p4_guard_2025-11.log`,
`p4_exact_legacy_2026-10.log`, `p4_exact_legacy_2025-11.log`.

Step G batch (2026-09, 2026-08, 2026-07): launched 3 parallel under
`nice -n 10`, `timeout 7200`; selection wrote 87,661 / 89,259 / 88,445 games.
All three exited at the build-report step (`ValueError: ... is not in the
subpath`) because `--out` was passed relative while `ROOT` is absolute.
`train.jsonl.gz` was written (453-460 MB each); postfilter, shards and mask
sidecars did not run. No restart was attempted. Batch did not include top
stratum v2; that remains approved but blocked until the regular pools finish.
Build log births 2026-11-23 03:04:13 +0800 (all three); deaths
03:44:24 / 03:44:37 / 03:44:21 +0800 (19:44:24 / 19:44:37 / 19:44:21 UTC
2026-11-22). Wall 40m11s / 40m24s / 40m08s.
Recovery Step 1 (commit `8c245e2`): `build_monthly_p1.py`,
`postfilter_monthly_p1.py`, `build_top_stratum.py`, `p1_select.py` now
`resolve()` `--out`; report/sidecar paths fall back to absolute strings when
outside ROOT. `tests/test_monthly_pipeline_paths.py` covers relative and
absolute `--out` plus a 200-game build -> postfilter -> shards -> mask smoke
run (3 passed; related suites 15 passed). `tools/human_shard_builder.py`
(untracked) also resolves `--source`/`--out`.
Recovery Step 2 (read-only): all three `train.jsonl.gz` pass `gzip -t`, 0 bad
JSON lines, final line complete, 0 `*.tmp`. Rows 4,385,887 / 4,440,227 /
4,398,638; games with rows 87,587 / 89,188 / 88,390. The 74 / 71 / 55
selection minus JSONL games are all zero-move games present in the dump
(not corruption), matching the 2025-11 build's 82 zero-row games. Logs
`p4_gzip_t_batch1.log`, `p4_jsonl_verify_batch1.log`,
`p4_missing_gids_batch1.log`.
Blocker: `postfilter_monthly_p1.py` cannot run alone from an existing JSONL.
It unconditionally loads `build_report.json` and `manifest.json` after
rewriting `train.jsonl.gz` (lines 192 and 217), and neither file exists for
these months, so it would drop frozen rows then crash. Shards and mask can
run alone. Step 3 was not launched; data integrity is clean, tooling is not.


Recovery Step 3-4 (2026-11-23): `postfilter_monthly_p1.py --rebuild-report`
(commit `8aed436`) copies the original to `train.jsonl.gz.orig`, filters
atomically, and regenerates `build_report.json` / `manifest.json` from the
JSONL plus `selection.json`; invariant `selected == games_with_rows +
zero_move_games` holds. Canary 2026-09 then 2026-08/07 in parallel produced
4,359,164 / 4,414,574 / 4,372,768 filtered rows (games 87,587 / 89,188 /
88,390; zero-move 74 / 71 / 55); frozen rows dropped 26,723 / 25,653 /
25,870; `bad {}` each. Shards: 4,463,784,064 / 4,520,523,904 /
4,477,714,560 state bytes, 0 illegal. Masks written. Logs
`p4_{postfilter,shards,mask}_<month>.log`.
Top stratum v2 for 2026-07/08/09 (header-first, casefold, disjoint from the
month's regular selection, `--drop-frozen-eval`): 22,318 / 27,229 / 30,196
games, 1,117,328 / 1,357,325 / 1,524,375 rows; top-mover rows 628,738 /
781,887 / 904,639. Shards/masks built; logs `p5_build_top_v2_<m>.log`,
`p5_shards_top_v2_<m>.log`, `p5_mask_top_v2_<m>.log`.
Integrity verifier `tools/human_preflight/monthly/verify_pool.py` (originally
commit `d6b79f3`; commit `38c2601` adds `--top-pool`, which allows the 50
acquisition-meta accounts in top-stratum rows while still enforcing API-gid,
held-out, bot and frozen gates). Final six-pool run PASS:
`diagnostics/logs/p4_integrity_gates.json`. Rows == shard manifest ==
`_COMPLETE` == mask == build report == verification for every pool; duplicate
legal indices 0; all 15 cross-pool gid overlaps 0; held-out 0; bot 0;
frozen 0.

Full run 1 launched 2026-11-23 22:43 +0800 under `nice -n 10`
(`diagnostics/full_run1_driver.py`, supervisor PID 724651, worker 724652;
log `diagnostics/logs/full_run1.log`). Base iter235 SHA-256 verified. Pool =
P1 2026-10 + 2025-11 + 2026-07/08/09 regular + top v2 2025-11/2026-10 +
2026-07/08/09 = 26,417,420 rows; dry run PSS 1.20 GB. Steps 206,000
(`floor(2*rows/256/1000)*1000`, inside 150k-250k); 2 passes, batch 256,
LR 3e-4 with 250-step warmup, `legal_mass_lambda=1.0`, multiplier 1.0,
milestones every 10,000 (kept), crash checkpoint every 500, probe every
5,000, prefix `full1_`. Supervisor retries at most twice. Memory sampler PID
642292 appends to `diagnostics/logs/p4_mem_batch1.log`; abort thresholds
MemAvailable < 4 GB or `/mnt/c` free < 25 GB.
Background builder PID 725026 (`diagnostics/build_remaining_months.sh`, log
`diagnostics/logs/p6_remaining_months.log`, status
`p4_remaining_months_status.txt`) builds the seven remaining regular P1
pools: 2025-12, 2026-01..06. Those dump dirs had no `games_meta.jsonl`, so
the script runs `parse_month.py` first, then select/build/postfilter
(`--rebuild-report`)/shards/mask, sequentially at nice 10 with
`timeout 5400` per stage. Top strata for those months are deferred.

Full run 1 was stopped twice for slow data loading and restarted from the
newest crash checkpoint. Changes landed on 2026-11-24:
`BlockShuffleSampler` (512-row chunks, 512-chunk shuffle buffer; replaces
exact-uniform D6 order), `BoardData` 512-row chunk cache, exact `pread` of
chunk bytes with `POSIX_FADV_RANDOM` (kernel read-ahead on this 8 MB
read-ahead device caused 100x amplification), and a lazy-pool resume fix
that no longer skips 21,998 batches when the block-shuffle order restarts.
Commits `f102215`, `6dd86ed`, `bcc3978`, `d54ed03`, `f829416`, `41bd213`.
Loader benchmark: 37.86 batches/s, 9,691 rows/s, PSS 3.5 GB, 3 major
faults/s over 2,000 batches.

Restart10 resumed from optimizer step 24,000 at 2026-11-24T05:07:59+08:00
and completed all 206,000 steps at 2026-11-24T07:55:40+08:00 (2 h 47 m
41 s, 18.09 steps/s average). The proposed 8 steps/s gate over steps
28,000-32,000 did not trigger. Final checkpoint
`model_data/full1_iter1.pth.tar`, 10.5 MB, sha256
`ed1655a6a12992ee5c5c38574a5301b6de10f6afc389a25a1bf3738e154918d6`;
20 milestone files `full1_step010000`..`full1_step200000` kept; sidecar
`full1_iter1.pth.tar.resume.pt`. Probe CE fell from 2.381924 to 1.451075 at
step 205,000.

Inference-only evaluation over validation, account_validation,
both_heldout, api_eval (casefold) and top_mover: full1 beats iter235 by
about 0.95 decision CE and pilot A by 0.065-0.090, with top-1 0.497-0.525.
Pilot A remains better at king-promotion top-1. Full table and artifacts:
`docs/FULL_RUN1_REPORT.md`, `diagnostics/logs/full_run1_eval.json`. No
promotion and no pointer change; arena results below.

Post-run correction and arena (2026-11-24): the first eval accidentally loaded
`model_data/current_net_trained8_iter3.pth.tar` (SHA `23413c01...f800`), not
the correct `diagnostics/human_only_run/model_data/current_net_b8c128_iter3.pth.tar`
(SHA `cd47a2ba...b0597`). The legal mask was not the cause; the checkpoint was
wrong. Correct iter3 CE: validation 1.558792, account_validation 1.571819,
both_heldout 1.582977, api casefold 1.680368, top_mover 1.615998. King detail
`diagnostics/logs/full1_king_analysis.json`. Arena 200 games each, 400 reads,
tau 0.5, 60 distinct openings available (not 100): full1 vs pilotA W/D/L
105/15/80, score 0.5625, Elo +43.7, pair Wilson 0.465-0.656, LLR +0.523,
inconclusive; full1 vs iter235 103/13/84, 0.5475, +33.1, 0.450-0.641,
LLR +0.384, inconclusive. No promotion. Builders were resumed after the
arena; the frozen timeout killed 2026-01 (rc=124), so the builder restarted as
PID 951018 and is rebuilding 2026-01.

Bigger arena (2026-11-25): `evaluation/arena_tournament.py` defaults to 150
seeded, distinct, non-forced validation openings, both colours, 400 reads, tau
0.5 for 8 plies, 4 workers. Five 300-game pairings ran in 3,671 s total
(1,471 games/h); 1,500 games. Bradley-Terry Elo anchored at iter235 = 0:
full1 +127.4 (95% CI +93.3 to +161.2), pilot A +103.4 (+71.2 to +136.0), iter3
+72.9 (+34.9 to +112.7), iter236 +21.1 (-28.6 to +72.5), iter235 0. Pair
scores: full1-pilotA 146/24/130 (0.5267, +18.5); full1-iter235 195/20/85
(0.6833, +133.6); full1-iter236 182/25/93 (0.6483, +106.3); pilotA-iter235
184/14/102 (0.6367, +97.4); iter3-iter235 165/32/103 (0.6033, +72.9). All SPRT
outcomes inconclusive; no promotion, no pointer change. The earlier +205 for
iter3 is not reproduced. Builders were paused for the arena; after it,
2025-12, 2026-01 and 2026-02 had completed and 2026-03 was in shards. They
were resumed on 2026-11-25 as PIDs 951018 (`diagnostics/build_remaining_months.sh`),
975874 (`timeout 5400`), 975875 (`human_shard_builder.py`); 2026-03 is building.
`/mnt/c` had 85G free at resume, above the 25G floor.

## Open questions
1. iter2 wall-time anomaly (688.7 s vs 532.6 s) has no logged cause.
2. Non-D10 test failures need a per-file fix decision.
3. Production pointer resolves iter236 via the glob fallback (`pipeline.py:600-640`); `operational_baseline.json` absent on disk.
4. P1 keeps 126 human-vs-bot train games / 2,725 rows (0.07%); new months exclude them. Removing P1's would need approval.
5. D5b sampler-position restore and D11 deletions remain deferred.
6. 2026-10 human-vs-bot accepted count: 2,967 now; old `ANALYSIS:47` said 2,966 -> earlier number not reproduced.

## Full run 2 — approved and executed (2026-11-25)

Status: **executed 2026-11-25**. The approved three-month fallback ran; the
proposal text below is retained as the approval record. No scheduler or pointer
changed and no checkpoint was overwritten. Execution details are in
`### Execution result` at the end of this section.

Base: `model_data/full1_iter1.pth.tar` (SHA-256
`ed1655a6a12992ee5c5c38574a5301b6de10f6afc389a25a1bf3738e154918d6`) plus its
optimizer sidecar `model_data/full1_iter1.pth.tar.resume.pt`. The sidecar is
restored as-is: no new warmup, no LR schedule reset.

Data: only months unseen by full1, regular P1 pools only (no top strata built
for these months). Every month must pass the same integrity gates before it is
included (rows == shard manifest == `_COMPLETE` == mask == build report ==
verification; duplicate legal indices 0; zero cross-pool gid overlap; heldout,
bot and frozen rows 0). Build state at execution:

| Month | Rows | Build | Gate |
|---|---:|---|---|
| 2025-12 | 4,405,232 | complete, rc=0 | passed 2026-11-25 |
| 2026-01 | 4,380,315 | complete, rc=0 | passed 2026-11-25 |
| 2026-02 | 4,317,350 | complete, rc=0 | passed 2026-11-25 |
| 2026-03 | 4,512,421 (build report) | shard job `rc=124` | not usable |
| 2026-04/05/06 | unknown | raw only | not built |

Proposed run (four built months, 2026-03 conditional on its gates):

- Rows: 17,615,318.
- Steps: `floor(17,615,318 / 256 / 1000) * 1000` = **68,000**.
- Samples: 17,408,000 = 98.82% of one pass; exactly one pass, no second epoch.
- Time at the measured full1 rate 20.582 steps/s: **3,304 s = 55 min**.
  At the slower restart10 average 18.09 steps/s: 3,759 s = 63 min.
- Fallback if 2026-03 fails its gate: 13,102,897 rows, **51,000 steps**,
  2,478 s = 41 min at 20.582 steps/s.

Fixed settings: batch 256, LR `3e-4` constant (optimizer state restored, no new
warmup), `legal_mass_lambda=1.0`, multiplier `1.0`, block-shuffle sampler,
one pass. Outputs: `diagnostics/human_only_run/full_run2/`, checkpoint prefix
`full2_`; abort rules identical to full1 (MemAvailable < 4 GB or `/mnt/c` free
< 25 GB; supervisor retries at most twice). No promotion and no pointer change.

Disk: `/mnt/c` currently has 85 GB free (floor 25 GB, so 60 GB usable). Each
complete prepared month occupies 5.5-5.6 GB. The four built months fit, and
there is capacity for about 10 further month-builds. The only unseen raw
months still on disk are 2026-04/05/06; building all three (~16.5 GB) leaves
about 43.5 GB above the floor, so all seven unseen months fit. No download is
permitted. If any further month is built and passes its gates before launch,
recompute rows and steps with the same formula and report the change.

Post-approval sequence: verify base and sidecar hashes, run the pool integrity
gate for every included month, launch under `nice -n 10` with the full1 abort
rules, and report checkpoints and the final SHA-256. Do not poll.

### Execution result (2026-11-25)

2026-03 did not finish: the shard job exited `rc=124` at 2026-11-25T00:45 and
no builder was live. The approved three-month fallback ran instead:
2025-12 + 2026-01 + 2026-02 = 13,102,897 rows, **51,000 steps**, one pass
(13,056,000 samples, 99.64%). Pool gates passed, entry probe CE 1.451164
(delta +0.000089), and the base/sidecar hashes matched. Driver PID 1004578,
worker PID 1004596.

Training: zero restarts, 2,709.293 s, 18.824 steps/s, 4,819 samples/s, LR
3e-4 constant, no new warmup. Final checkpoint `full2_iter1.pth.tar`, 11,051,475
bytes, sha256 `da5fd38ae0cf29a7e7e598ac4e90f0ed2afae167791a809761b1d18293430270`;
sidecar sha256 `c0a5462df26d45f1d40f37a1263f30faf8f4251d04b2eb11ae726f71343570f8`.
Probe CE 1.451164 -> 1.445373; no abort fired.

Evaluation (five frozen sets): CE improved on validation (-0.007400),
account_validation (-0.008330), both_heldout (-0.005054) and api_eval casefold
(-0.005906), but regressed on top_mover (+0.004676). Legal mass stayed near
0.996; king top-1 improved on validation 0.657191 -> 0.668731 and api_eval
casefold 0.671365 -> 0.687700.

Arena, 150 openings / 300 games per pairing: full2 vs full1 145/34/121,
0.5400, +27.9 Elo (95% CI -27.7 to +83.4), LLR +0.473, inconclusive; full2 vs
iter236 202/21/77, 0.7083, +154.1 Elo (+93.3 to +215.0), LLR +2.799,
inconclusive. Bradley-Terry anchored at full1: full2 +27.9 (-5.8 to +66.8),
iter236 -126.3 (-179.3 to -74.2). Restricted to the 368 games with no king
promotion available, the fit gives full2 -2.0 Elo (CI -46.7 to +45.0) anchored
at full1 (pair full2-full1 75/24/76), so the CE gain does not carry over to
general Elo; it is concentrated in king-promotion-available games.

Full1 coverage reconstruction (seed 235, four restart segments): 0 times
0.00%, 1 time 20.62%, 2 times 67.43%, 3+ times 11.94% (4+ 6.80%). No row
unseen. Details and artifacts: `docs/FULL_RUN2_REPORT.md`,
`diagnostics/logs/arena_full2_tournament.json`,
`diagnostics/logs/full_run2_eval.json`,
`diagnostics/logs/full1_coverage_hist.json`. No promotion and no pointer
change. No builder was live to SIGCONT.

## Full run 3 — executed (2026-11-25)

Approved continuation after full2: one pass over 2026-03 only, starting from
full2 final plus its optimizer sidecar. 2026-03 shards were rebuilt; all pool
gates passed (rows/report/verification/shard = 4,512,421, duplicate legal 0,
top-mover rows 0, API/held-out/bot/frozen clean).
`floor(4,512,421/256/1000)*1000` = 17,000 steps. Base sha
`da5fd38a...430270`; sidecar sha `c0a5462d...43570f8`, optimizer_steps 51,000.
Entry probe CE 1.443943 (reference 1.445373, inside +/-0.003).

The first three attempts were killed by a speed-gate bug: after measuring
16.45 steps/s over 6,000-10,000, the gate restarted a one-step window and
aborted at 7.98 steps/s. Fixed in commit `463ac19`; the gate now runs once.
Resumed from crash batch 11,221 and finished. Final checkpoint
`model_data/full3_iter1.pth.tar` sha
`40c6034a8ae8e9282641a0509aa3fb3828f22de01ba5d7f8cd02ff36d9e5b585`,
sidecar sha `7bbe67ca...23501d`. Final segment step 11,221 -> 17,000 in
593.204 s; steady rate 16.45 steps/s; final loss 0.5514; peak VRAM 261.9 MB;
total wall all attempts 1,927 s.

Evaluation vs full2: CE improved on validation (-0.003399),
account_validation (-0.003181) and both_heldout (-0.008773); regressed on
api_exact (+0.005948), api_casefold (+0.008712) and top_mover (+0.001926).
Legal mass ~0.9965. King-promotion top-1 fell sharply on every set, e.g.
validation 0.668731 -> 0.575288 and api_exact 0.700803 -> 0.604418.

Arena, 150 openings / 300 games per pairing: full3 vs full2 140/34/126,
0.5233, +16.2 Elo (95% CI -39.2 to +71.7), LLR +0.243, inconclusive; full3 vs
iter236 195/27/78, 0.6950, +143.1 Elo (+83.0 to +203.2), LLR +2.615,
inconclusive. BT anchored full2: full3 +16.2 (-22.0 to +50.1), iter236 -126.8
(-179.5 to -71.5). Restricted to the 324 games with no king promotion
available: full3 +31.7 Elo (-22.3 to +87.1) over full2; pair 76/16/62. Unlike
full2, the no-king point estimate is positive, but the CI still includes zero.

Full2 coverage: 51,000 batches of 256 = 13,056,000 of 13,102,897 rows seen
once (99.642%); 46,897 unseen (0.358%); no row seen twice. Artifacts:
`docs/FULL_RUN3_REPORT.md`, `diagnostics/logs/full_run3_eval.json`,
`diagnostics/logs/arena_full3_tournament.json`,
`diagnostics/logs/full2_coverage_hist.json`. No promotion, no pointer change,
no push.

## Full run 4 — executed (2026-11-25)

Approved continuation after full3: one pass over the newly built regular P1
months 2026-04, 2026-05 and 2026-06, starting from full3 final plus its
optimizer sidecar. Build finished `ALL DONE` at 10:48:44; all pool gates passed
(rows/report/verification/shard 4,475,474 + 4,518,442 + 4,478,928 =
13,472,844; duplicate legal 0; top-mover 0; API/held-out/bot/frozen clean; gid
overlaps 0). `floor(13,472,844/256/1000)*1000` = **52,000 steps**. Base sha
`40c6034a...e5b585`; sidecar sha `7bbe67ca...23501d`, optimizer_steps 17,000.
Entry probe CE 1.441633 (reference 1.443542, inside +/-0.003).

Completed on attempt 1 with no restarts. 52,000 steps, 13,312,000 samples
(98.81% of one pass), train loop 3,194.229 s, 16.279 steps/s, final loss
0.5618; grad mean 1.0831, max 5.2291, 20 non-finite, clip 0.5862; peak VRAM
261.9 MB. All ten D3 probes stayed below the 1.441633 baseline; the 6k-10k
floor of 8 steps/s passed. Final checkpoint `model_data/full4_iter1.pth.tar`
sha `f0f958a1bcd0115ffb352750fd7b6f260c096905e993c06edd1e9e9aea502721`,
sidecar sha `e375d904...f214be`, optimizer_steps 52,000. Status
`full4: COMPLETE`.

Evaluation vs full3: CE improved on validation (-0.003705),
account_validation (-0.002067) and both_heldout (-0.003328); regressed on
api_exact (+0.004302), api_casefold (+0.001251) and top_mover (+0.006147).
Top-5 improved on every set. Legal mass ~0.9958-0.9969. King-promotion top-1
rose on every set (validation 0.575288 -> 0.582043; api_exact 0.604418 ->
0.633534), recovering the full3 regression.

Arena, 150 openings / 300 games per pairing: full4 vs full3 138/42/120,
0.5300, +20.9 Elo (95% CI -34.6 to +76.3), LLR +0.335, inconclusive; full4 vs
iter236 217/20/63, 0.7567, +197.1 Elo (+132.7 to +261.5), LLR +3.466,
**accept H1** (first crossing in this chain). BT anchored full3: full4 +20.9
(-16.2 to +56.1), iter236 -176.2 (-233.8 to -120.6). Restricted to the 349
games with no king promotion available: full4 +22.5 Elo (-27.3 to +72.5) over
full3; pair 81/19/70. The no-king point estimate is positive but the CI
includes zero.

Full3 coverage: 17,000 batches of 256 = 4,352,000 of 4,512,421 rows seen once
(96.445%); 160,421 unseen (3.555%); no row seen twice. Artifacts:
`docs/FULL_RUN4_REPORT.md`, `diagnostics/logs/full_run4_eval.json`,
`diagnostics/logs/arena_full4_tournament.json`,
`diagnostics/logs/arena_full4_tournament_restricted.json`,
`diagnostics/logs/full3_coverage_hist.json`. No promotion, no pointer change,
no push.

## Full4 versus full1 and full2 (2026-11-25)

Arena defaults: 150 validation openings, both colours, 300 games per pairing,
400 reads, temperature 0.5 for 8 plies. full4 vs full1 170/28/102, score
0.6133, pair Elo +80.1, LLR +1.486 (inconclusive); full4 vs full2 133/34/133,
score 0.5000, pair Elo 0.0, LLR -0.080 (inconclusive). Combined with the
existing full4-vs-iter236 arena (217/20/63) and anchored on iter236, 900 games
give: full1 +116.9 (95% CI +62.4 to +177.2), full2 +197.1 (+145.0 to +255.2),
full4 +197.1 (+155.5 to +242.7), iter236 0.

Restricted to the 521 games with no king promotion available: full1 +159.8
(+79.0 to +249.1) over 159 games; full2 +249.7 (+178.8 to +333.6) over 183;
full4 +230.7 (+175.9 to +295.3) over 521; iter236 0 over 179. Pair scores:
full4-full1 0.6006, full4-full2 0.4727, full4-iter236 0.7905. Artifacts:
`diagnostics/logs/arena_full4_vs_full1_full2.json`,
`diagnostics/logs/arena_full4_vs_full1_full2_iter236.json` and
`..._restricted.json`.

## King-promotion regression full2 to full3 (2026-11-25, read-only)

Validation (same 3,553 king rows every model): full2 top-1 0.668731, mean p
0.406707, decision CE 1.432564, legal mass 0.996655; full3 0.575288, 0.333622,
1.429164, 0.996521; full4 0.582043, 0.350814, 1.425459, 0.996677. api_eval
casefold top-1: full2 0.687700, full3 0.599616, full4 0.633534.

Milestones: full2 at 10k/20k/30k/40k/50k/final = 0.650718, 0.674078,
0.711793, 0.619195, 0.688432, 0.668731 (no trend, range 0.62-0.71). full3 at
10k = 0.626794, final = 0.575288, while decision CE improves 1.430974 to
1.429164. The decline is progressive within full3, not a reset at its start.

Training-pool king rows: 2025-12 22,343 / 4,405,232 (0.5072%), 2026-01 22,109
/ 4,380,315 (0.5047%), 2026-02 21,550 / 4,317,350 (0.4992%), 2026-03 22,970 /
4,512,421 (0.5090%). Full2 total 66,002 / 13,102,897 (0.5038%) versus full3
22,970 / 4,512,421 (0.5090%). King-row policy weight 0.545-0.550 in every
pool; value weight about 0.030. Full2 and full3 match on batch 256, constant
LR 3e-4 with no new warmup, legal_mass_lambda 1.0, top-mover multiplier 1.0,
AMP clip 1.0 and one deterministic pass; only data month and step count differ.
Clip fraction was 0.4452 in full2 and 0.1925 in full3.

Most likely cause: catastrophic forgetting of the rare king-promotion class
under continued constant-LR optimization on a single new month with no replay.
Data composition, king-row weighting and training configuration are ruled out;
full4, trained on three months, partially recovers. Artifacts:
`diagnostics/logs/full_run{1,2,3,4}_eval.json`,
`diagnostics/logs/full23_milestone_eval.json`,
`diagnostics/logs/king_share.log`.

## Full4 promotion readiness (2026-11-25, read-only)

- `encoding_version` is 1 at top level and in `model_config`; the production
  loader `beta_chess.checkpoint.load_model_checkpoint` loads full4 and returns
  True. Parameter count 2,743,821.
- Size 11,051,475 bytes; sha256
  `f0f958a1bcd0115ffb352750fd7b6f260c096905e993c06edd1e9e9aea502721`.
- 100-game search sanity versus iter236 at reads 800 and tau 0: 80 wins, 4
  draws, 16 losses, score 0.82, point Elo +263.4; 27 games had king promotion
  available and 13 played it; 260 s wall. Artifact:
  `diagnostics/logs/sanity_full4_vs_iter236_reads800_tau0.json`.
- Production pointer: `pipeline._resolve_pinned_baseline` (pipeline.py:597-638)
  reads `model_data/operational_baseline.json`; that file and `anchors.json`
  are absent, so it falls through to the `current_net_b8c128_iter*.pth.tar`
  glob and picks the highest iteration, currently iter236. `_PINNED_BASELINE`
  is set at pipeline.py:1183. `full4_iter1` does not match that prefix, so it
  is not production-resolved.
- Promotion requires active `evaluation.promotion_mode` (default is `shadow`,
  which never writes the baseline), a gate iteration aligned to
  `promotion_every_n_iters` (default 5), and an SPRT `accept_h1` against the
  pinned iter236. Active mode then writes `operational_baseline.json` with the
  candidate path; a non-accept outcome reverts the candidate. No promotion or
  pointer change was performed.

## Full run 5 (full5-lite B) — launched 2026-11-25 15:06 UTC

Approved phrase: `APPROVE TRAIN full5-lite B`. Plan:
`docs/FULL_RUN5_PROPOSAL.md`; numbers: `docs/NUMERICAL_DECISIONS.md`
(section "Full run 5 (full5-lite B)"). Code commit `bda7860`.

Data: 9,726,887 top-stratum v2 rows (2025-12..2026-06) + 3,242,296 seeded
replay rows (seed 235, runtime index view) = 12,969,183 rows; 25,000 of the
25,330 full 512-row chunks in one seed-235 permutation, cut into 10 segments of
2,500 chunks = 5,000 steps each, 50,000 steps at batch 256. The above-cap
stratum is not built and not used.

LR option B: constant 3e-4 to global step 35,000, linear decay to 3e-5 at
50,000. Boundary checkpoints are atomic (model + sidecar + sha256 manifest);
all 10 are kept; PAUSE is checked at every boundary; the supervisor resumes up
to 2 times from the last verified boundary.

Launch: `nohup diagnostics/full_run5_driver.py` in
`diagnostics/human_only_run/full_run5/`; supervisor PID 1457050, segment-0
worker PID 1457077. Entry probe CE 1.438111133 versus expected 1.438111121
(tolerance 0.003). First 1,000 steps: 11.239 steps/s -> ETA 49,000 steps =
1.21 h (`full5_eta_launch.json`).

Rules: validation CE <= 1.420459 OR full5-vs-full4 Elo 95% CI lower bound
above 0 over 600 games; guard CE <= 1.4285; abort on two consecutive probes
above 1.438111 after step 5,000 or below 8 steps/s over steps 6,000-10,000.
No promotion and no pointer change in any outcome. Post-run: 5 frozen-set
eval, 600-game arena (2x300), 300 games vs iter236, no-king table,
`docs/FULL_RUN5_REPORT.md`, then this file is updated.

## Full run 5 (full5-lite B) — outcome 2026-11-25 15:23 UTC: FAILED, gate FAIL

The run stopped itself on the pre-registered probe abort at global step 15,000
(segments 0 and 1 complete, segment 2 finished its 5,000 steps then the
boundary probe tripped the rule; worker exit 7, supervisor not retrying,
`resumes=0`). Probes: 5,000 -> 1.447549, 10,000 -> 1.446436, 15,000 ->
1.459928, against the step-0 baseline 1.438111. Throughput 14.98 and 17.42
steps/s, well above the 8/s floor.

Terminal model `full5_seg02_iter1.pth.tar` sha256
`7ab1fbd6c186e920dc03245e1799ebdff4723fe77b1ac9e7b0dfab1795c0079d` (step
15,000); last verified boundary `full5_seg01_iter1.pth.tar` sha256
`fc1bf171843e6dd20b5ab116378cebaba45a1310d7067d003c2158d4737852f9` (step
10,000, validation CE 1.435496). Checkpoints live in
`diagnostics/human_only_run/full_run5/model_data/`.

Evaluation of the terminal model: validation CE 1.445534 (top-1 0.510725,
top-5 0.836803, legal mass 0.996396, king 3,553 rows top-1 0.665916, mean p
0.401339); account_validation CE 1.452565; both_heldout 1.478376; api_eval
1.395073 exact / 1.425846 casefold; top_mover 1.347438.

Arena vs full4: seed 235 128/38/134 (score 0.4900, Elo -6.9); seed 236
116/45/139 (0.4617, -26.7); pooled 600 games 244/83/273 (0.4758, Elo -16.8,
bootstrap 95% CI [-40.1, +6.4]). Arena vs iter236: 300 games 205/22/73
(0.7200, Elo +164.1, SPRT accept H1).

Gate: CE 1.445534 > 1.420459 (fail), Elo CI lower -40.1 <= 0 (fail), guard
1.4285 also failed (+0.020075 vs full4). Pretraining stops. No promotion, no
pointer change; iter236 stays pinned. Report: `docs/FULL_RUN5_REPORT.md`;
machine summary `diagnostics/human_only_run/full_run5/full5_outcome.json`.

## Proposed value pilot from full4 (D8, not approved, no training run)

Status: proposal only (2026-11-26). No training, no checkpoint change, no
promotion is authorized by this section. All numbers are "proposed" in
`docs/NUMERICAL_DECISIONS.md` and must be approved before any run.

Base: `model_data/full4_iter1.pth.tar` (sha256 `f0f958a1...502721`), human-only
pool and loader unchanged, 15,000 steps per arm, batch 256, AMP, clip 1.0,
LR 3e-4 constant, no new warmup, legal_mass_lambda 1.0, multiplier 1.0.
Three arms, each evaluated on the frozen validation set plus the oracle
opening-line holdout:

| Arm | Value loss coefficient | Per-game value weighting | Oracle mix | Proposed wall time |
|---|---|---|---|---|
| V0 | 0.035 | no (per-row, current) | none | ~20 min |
| V1 | 0.3 | yes (each game total weight 1) | none | ~22 min |
| V2 | 1.0 | yes | 10% oracle rows (<=25 per 256-row batch), training lines only | ~25 min |

Oracle rows come only from `datasets/opening_book/book_positions.jsonl` exact
labels (2305 rows, 1047 loss / 1258 win from side to move); the split is by
opening line (`line` field), 20% of lines held out (sha256(235:line), holdout
`f3d5_new`, 316 rows). Oracle policy weight is 0; value weight is 1.0. The
held-out 20% of lines are never mixed into V2 training; they are the gate-2
oracle evaluation set. V0/V1 use no oracle rows and are scored on the same
holdout.

Time basis: full5 measured 14.98-17.42 steps/s, so 15,000 steps is 14.4-16.7
min of training; add about 4 min for the entry probe, validation pass, and
oracle holdout. The table rounds that to 20/22/25 min per arm, single GPU,
single writer. V1 adds per-game weight bookkeeping and V2 adds the oracle
sampler, hence the small increments. Total pilot budget is about 67 min, not
including any arena or promotion run (both need separate approval).

Gates (all must pass for an arm to be eligible for any follow-up):
1. Held-out value CE improves versus full4 in every ply bucket (<=10, 11-30,
   31-60, >60) and overall on the validation set.
2. Held-out oracle accuracy (opening-line holdout) is strictly above full4.
3. Policy CE regression on validation <= 0.003 versus full4 (1.425459).
4. The D2 search ablation is preserved: full4-lineage MCTS 400 beats the same
   checkpoint's policy-only argmax with Elo 95% CI lower bound > 0.

No promotion or pointer change results from this pilot; it only selects a
value-loss setting for a later approved run.

## Latest diagnostics and search change (2026-11-30)

The 2026-11-26 play-strength diagnostics are recorded in
`docs/PLAY_STRENGTH_DIAG.md`. Against random play, full4 MCTS 400 scored
98/1/1 (Elo +726.9, 95% CI [+387.5, +1066.4]); raw policy argmax scored
48/6/46 (Elo +6.9, 95% CI [-88.2, +102.1]). Search ablations against full4
MCTS 400 lost 594.2 Elo for policy argmax, 405.5 for MCTS 100, and 335.4 for
value q forced to 0. full4 MCTS 400 lost to MCTS 1600 with score 0.143
(-310.6 Elo). Value validation CE is 0.901960 versus 0.823273 for a constant
predictor (sign 0.6388, AUC 0.7344, ECE(5) 0.1012). Against Fairy-Stockfish 14
at n1000, full4 MCTS 400 scored 0.0900 (-401.9 Elo) and full4 MCTS 1600
scored 0.2683 (-174.3 Elo).

Commit `5272a0c` (2026-11-28) adds `forced_chain_max` to the native search
(`native_core/src/search.rs`), default 64, capping forced-chain walks;
`forced_chain` remains off by default. Both flags are exposed through
`SearchParams::from_dict()` but are not added to `_mcts_params()` in
`search/common.py`, so callers must pass them explicitly.

No training run, arena, promotion, or pointer change followed the full5
failure. `model_data/current_net_b8c128_iter236.pth.tar` remains pinned and
`training_checkpoint.json` still records `last_completed_iteration: 235`.
The V0/V1/V2 value pilot remains unapproved.

## SEARCH_FORCED / value-readiness pilot (proposed 2026-12-09, NOT RUN)

Name: SFV-1 value pilot. This is the S10 CONDITIONAL pilot; it needs explicit
user approval before any training or arena.

Data: human validation/train rows from
`datasets/human_antichess_preflight/prepared/monthly_p1_2026-10_optionB/`
(3,866,847 pool rows), per-game weighting, plus a 10% oracle mix from
`datasets/opening_book/book_positions.jsonl` (3,363 rows, 2,305 exact WDL).
Held-out oracle split is by opening line, seed 235, 20% of lines: the single
held-out line is `f3d5_new` with 316 rows. Never mix held-out lines into
training.

Arms: V0 value weight 0.035 (baseline); V1 value weight 0.3 plus per-game
weighting; V2 value weight 1.0 plus per-game weighting plus 10% oracle mix.
Search flags for this pilot: `forced_chain` and `mcts_solver` ON at 400 reads
for the arena confirmation; all model defaults stay OFF.

Gates (all must pass):
1. Held-out value CE beats the per-phase constant in every bucket, not just
   overall: plies 1-10 < 0.793008, 11-30 < 0.794362, 31-60 < 0.834330,
   61+ < 1.174856 (`diagnostics/logs/s8_v1_value_calibration.json`).
2. Held-out value AUC and ECE are reported; ECE must be <= 0.05 (full4 0.0992,
   calibrated 0.0210).
3. Policy CE regression on validation <= 0.003 versus full4.
4. Arena at 400 reads versus plain full4: score CI lower bound > 0.5 is not
   required, but no gate may show a regression worse than 50 Elo.
5. Fairy-Stockfish n1000 rung at 1,600 reads must not fall below the current
   0.285000 (`diagnostics/logs/search_forced_p7_fairy.json`).

Time estimate: 15,000 steps per arm at the measured 14.98-17.42 steps/s is
14.4-16.7 min; with evaluation about 20/22/25 min for V0/V1/V2 (~67 min total).
Add 300-game arena (~10 min) and the 300-game FSF n1000 rung (~5 min), so the
pilot is about 80-85 min on one GPU, one writer. No training, arena, promotion,
or pointer change is approved by this document.

## VALUE_PILOT_SFV S6 evaluation (2026-12-09, inference only; no training)

Leak decision executed as approved: G3 is scored on CLEAN positions as primary
and all 316 as secondary. Clean definition = position key (first 4 FEN fields,
halfmove excluded) absent from every V3 training row of any source. Measured
clean = 312, not the expected 309: the 7 leaked training rows collapse to 4
unique position keys (depths 1-4 of `f3d5_new`; depths 1-3 duplicated across
p1_2026-08 and top_2026-08). No retraining, no data deletion.

Value (fast value-head eval, `diagnostics/logs/sfv_s6_value_eval.json`):
validation CE full4 0.901960, V0 0.904366, V1 0.900554, V2b 0.899068, V3
0.906361. Train-minus-validation gap between -0.003016 and -0.003695 (no
overfit). G1 fails for every arm including full4: CE is above the per-phase
constant in plies 1-10, 11-30 and 31-60; only 61+ beats it. The S3 absolute
thresholds (0.793008 / 0.794362 / 0.834330) are far below measured CE and are
withdrawn as written.

Oracle, corrected labels (`sfv_s6_value_eval_oracle_stm.json`): clean-312 CE
full4 0.669328, V1 0.678112, V2b 0.679921, V0 0.685600, V3 0.701175; all-316
0.671611 / 0.679724 / 0.681617 / 0.687540 / 0.703342. full4 wins; V3 is worst.
Command-level cause: `beta_chess/oracle_mix.py:28` keys `wdl_stm` on
(classification, side_to_move) although `classification` is already relative to
the side to move. Every black-to-move row was inverted; 1,301 of 2,710 exact
positions (6,505 rows) were wrong in V3. Correct map: won -> +1, lost -> -1,
unproven -> None. Fix plus tests are part of the V4 proposal; V3 stays as run.

Composition (step 1): V3 sources `{6 human: 17,145,534; 9 oracle: 15,235}`
(`data_loader.py:71-85`; `sfv_pilots_all.log`). FSF-labelled rows = 0, under any
source id. V3 = V2b + 0.09% oracle; the FSF label effect was NOT tested. Oracle
row share 0.088778%; oracle value-loss weight share 0.078967% (13,550 exact
rows at stored 0.035 vs 17,145,534 human at 0.035). Stored weight is identical
for human and exact oracle (0.035); value_weight_scale 28.5714 makes both
effective 1.0. Non-exact oracle rows carry weight 0.

S6 status: value eval DONE; 5-set policy eval + king top-1 DONE
(`diagnostics/logs/sfv_s6_policy_eval.json`). Validation policy CE full4
1.425459, V0 1.422599, V1 1.420350, V2b 1.422279, V3 1.419813: every arm
passes G2 (<= +0.003). King top-1 (3,553 rows): full4 0.5820, V0 0.7019,
V1 0.6907, V2b 0.6941, V3 0.6062. G3 direction: CE lower is better, sign/AUC
higher is better. Arena chain DONE: V2b, V1, V3, V0 vs full4, 300 games each,
400 reads, flags OFF; 1,200 games in 1,532.5 s. Bradley-Terry anchored at
full4 = 0: V2b +71.6 [+34.9, +108.8], V3 +54.9 [+19.7, +91.2], V1 -9.3
[-45.5, +26.7], V0 -17.4 [-51.4, +18.5]; all SPRT inconclusive. Combine JSON
`diagnostics/logs/sfv_s6_arena_tournament.json` sha256 `651cebb5...e0891075`.
Label parity test (`diagnostics/logs/sfv_s6_label_parity.log`): 500 book rows,
0 mismatches (234 with move evidence); 500 Watkins nodes, 480 inline-child
nodes verified, 15 leaf + 5 transposition cuts unverifiable, 0 mismatches.
Report `docs/VALUE_PILOT_REPORT.md`. Oracle inventory (step 3) DONE; see
`diagnostics/logs/sfv_s6_oracle_inventory.json`: book 3,363 rows / 3,026 exact;
Watkins 9 trees / 443,321,479 nodes; LCTB 2-4 piece 2,802 files / 404.1 MB;
`/home/youpiter/work/BOOKS` empty; endgame positions UNKNOWN without a decoder.

V4 proposal is recorded in `docs/NUMERICAL_DECISIONS.md` section "VALUE_PILOT_SFV
S6 + V4 proposal". No training is approved. Next gate: `APPROVE TRAIN V4
<variant>`; variants 5%, 10%, 20% oracle share.

## VALUE_V4W_LOOP — 2026-12-10 (executed, BREAK round 1)

- Skill run: 1 of 8 rounds; driver stopped after segment 5 (25,000/30,000 steps)
  on probe 1.447298 > 1.441823. User approved evaluating the completed seg5
  checkpoint; no retrain.
- Candidate r1 seg05 sha256 `bba21c25...8515235`, sidecar `60778c22...707faf6`,
  sidecar_steps 5000. BEST remains V2b sha256 `9514e07a...45ebfcf2`.
- Eval r1: value CE validation 0.909558 (V2b 0.899068), train200k 0.906778
  (0.895739), oracle clean 0.976035 (0.999570), oracle train 0.563792
  (gap +0.412243), AUC 0.7009 (0.7373), ECE 0.0976 (0.0984), policy CE
  1.433899 (1.422279), king top-1 0.590205 (0.694061).
- Arena r1 vs BEST: 156/26/118, score 0.563333, Elo +44.246 [-11.566, +100.059];
  vs random 98/1/1. Decision **BREAK**: policy CE > BEST + 0.01 by 0.001620.
  `loop_state.json` stop_reason `STOP_BREAK`, rounds 1, stall 0.
- S4 charts `diagnostics/logs/charts/v4w_s4_01..09*.png`; search sanity BEST vs
  iter236 100 games 800 reads tau 0: 88/2/10, score 0.89, +363.199 Elo, 124.3 s.
- S5: books 82 / 47,892,666 nodes / 20,708,979 certifiable; spot verify 223/223
  legal+flip, 39/262 replay failures. Own LCTB decoder FAIL: 5,000 check
  1,059 resolved / 0 contradictions, but confirmed error `8/8/8/8/8/4kp2/8/5K2
  b - - 0 1` (brute Win, own Draw). Watkins unique UNKNOWN; 30k sample 14,295
  unique, depth 0-40. V5 proposal only, book-only first.
- Report `docs/VALUE_V4W_LOOP_REPORT.md`. No promotion, no pointer change, no
  push. Next gate: fix LCTB/book replay, then `APPROVE TRAIN V5 <share>`.
