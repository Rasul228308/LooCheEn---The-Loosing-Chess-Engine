# AGENT_STATE (single source of resumable state)

Updated: 2026-11-22. Git root: `/home/youpiter/work/betachess`.
This file replaces long chat memory. Update it at the end of every phase.

## Current phase
- Phase 0 (opencode setup slim): DONE, commits `aa248de`, `7ec97fd`.
  Session dir was moved to the repo root; project config now verifiably loads
  (`opencode debug config`: document = `opencode.json`, instructions `['AGENTS.md']`).
- Phase 1 (re-verify facts): DONE; `GO PHASE 2` received 2026-11-22 and approved
  corrections applied (sizes, unstamped checkpoints, skips, SPRT, resume, VRAM).
- Nav cleanup Steps 0-3 DONE; tag `pre-nav-cleanup`=`7ec97fd`, commit `29ed202`, 0 candidates, D-NAV1 proposed; no deletes. Logs `diagnostics/logs/navclean_*.log`; fingerprints identical except `diagnostics/`. Step 4 gate: `APPROVE MERGE <id>`.
- Phase 2 (decision sheet): IN PROGRESS; decision sheet delivered for review.
  Gate: `APPROVE D1,D2,...` before any code edit or run.
- Phase 3 (pool audit + fill): not started. Gate: `GO PHASE 3`, then
  `APPROVE DOWNLOADS <months>`.
- Training: forbidden until separate explicit approval. No training has run.

## Hard-rule reminders
A1 no run/push/delete/promotion without written approval. A2 files stay in repo. A3
do-not-touch: `tools/diagnostics_orchestrator.py`, its tests,
`docs/diagnostics_orchestrator_gaps.md`, `config.py`, `tools/README.md`.
A10 never move/overwrite iter235, iter1/2/3, production iter236.

## Decisions register (D1-D14, all status "proposed")

| ID | Decision | Proposed default | Status |
|----|----------|------------------|--------|
| D1 | legal_mass_lambda | 1.0 if masked CE within 0.005 of lambda=0.1 AND legal mass >= 0.99; else 0.1 (provisional) | proposed |
| D2 | row split / no validation | train_fraction 1.0, no early stop/EMA/best-val, save last only, test steps==ceil(rows/256) | proposed |
| D3 | tripwire + fixed probe | 20k seeded decision rows, every 5k steps, log-only abort rule | proposed |
| D4 | non-finite grads | AMP skip counted/logged, hard stop only after 20 consecutive | proposed |
| D5 | resume correctness | restore CUDA RNG, sampler index offset, save every 1k keep last 2 (format change) | proposed |
| D6 | pool sampling | memmap all admitted train shards, uniform w/o replacement, seed base+pass, 2-pass + board-key cap 100 | proposed |
| D7 | optimiser | 3e-4 constant after 250-step warmup, AdamW wd 0.01, clip 1.0, batch 256, AMP | proposed |
| D8 | run length | 2*pool_rows/256 rounded down to 1000 steps | proposed |
| D9 | arena/SPRT standard | 200 games/100 openings, tau 0.5, 400 reads, Wilson CI over pairs, SPRT 0-20 Elo | proposed |
| D10 | tests | update test_models to log-prob contract; report other 5 failures | proposed |
| D11 | delete 7 root scripts | only after byte-identical P1 reproduction + integrity tests | proposed |
| D12 | pool tiers | A=P1, B=P1+verified months, C=12 months; largest tier with >=20 GB free | proposed |
| D13 | download verification | `zstd -t` (or python zstandard) + Content-Length + recorded sha256 | proposed |
| D14 | rating rule | reuse P1 selector exactly (mover-based >=1500), share mover<1500 reported | proposed |

No decision is approved. Only user approval messages change status.

## Artifact register

Phase 0 measurements (all `unverified` as token estimates; bytes are exact):

| Artifact | Value | Source |
|----------|-------|--------|
| fixed instruction blobs (this session) | 8,057 B total (~2,014 tok est.) | opencode.db `instruction_blob`, log `diagnostics/logs/p0_blobs.log` |
| + tool catalog blob | 5,434 B | `diagnostics/logs/p0_blobs.log:1` |
| + skills lists | 1,720 B (caveman 994, opencode 726) | `p0_blobs.log:2-3` |
| + global AGENTS.md | 414 B (file 335 B) | `p0_blobs.log:4` |
| + env/date blocks | 285 B + 17 B | `p0_blobs.log:5,6` |
| project `AGENTS.md` (git root) | 2.4 KB, 49 lines, loaded only when session dir is repo | `AGENTS.md`, `opencode debug config` |
| `_project_support/AGENTS.md` | 33,084 B, 644 lines, NOT loaded | `wc -lc` |
| `docs/agent/low_token_protocol.md` | 3,898 B, removed from instructions | `wc -lc` |
| global `~/.config/opencode/AGENTS.md` | 335 B, loaded every request | `wc -lc` |
| opencode version | v2.2.5 | `opencode --version` |
| MCP servers | none configured | `opencode mcp list` |
| plugins | opencode-dcp 3.2.0, orchestration-guard, rtk | `opencode plugin list` |

## Phase 1 artifact register (verified 2026-11-21/22)

Checkpoints (`diagnostics/logs/p1_1_hash.log`):

| File | Bytes | sha256 (short) |
|---|---|---|
| `model_data/current_net_b8c128_iter235.pth.tar` | 11,054,055 | `b20d78c14799cdb3...a49d88` |
| `model_data/current_net_b8c128_iter236.pth.tar` | 11,054,055 | `ed1a4c6447b76338...4398b` |
| `diagnostics/human_only_run/model_data/current_net_b8c128_iter1.pth.tar` | 11,053,775 | `2c3ce6e3951876cd...b932` |
| `..._iter2.pth.tar` | 11,053,775 | `79b18641714b8731...bfbd` |
| `..._iter3.pth.tar` | 11,053,775 | `cd47a2ba415bf71c...0597` |

Phase 1 approved corrections (2026-11-22):
- Sizes: iter235/iter236 11,054,055 B; iter1/2/3 11,053,775 B each.
- iter235/iter236 carry no `encoding_version` key (unstamped); not v1.
- AMP skipped steps: iter1=4, iter2=5, iter3=1 (final run); aborted iter3 attempt had 2.
- SPRT H0=0 Elo, H1=8 Elo, alpha=beta=0.05: LLR 2.3877 is correct; the
  "expected ~9.6" assumed H1=0.55 and does not apply.
- Resume replay skip cost ~2.6 s est. (0.503 ms/batch x 5,170); "~6 min" unverified.
- `peak_vram_mb` = `torch.cuda.max_memory_allocated()` (259.9 MB); 8 GB is device total.

- A10 text corrected 2026-11-22: iter235 measured 11,054,055 B; 11,053,775 B is
  the iter1/2/3 size. COVERAGE row H updated to PASS (`c12275e`).
- iter235/iter236 carry NO `encoding_version` key (top level and `model_config`).
  Write sites `beta_chess/checkpoint.py:39,:59`; value `encoding.py:13` (=1).
  Loader `beta_chess/checkpoint.py:267-276` tolerates absent tag (prints pre-king-
  promotion warning, loads, re-saves tagged). So iter235 has no stamp; it is not v1.
- Checkpoint selection is by explicit iteration number (`tools/checkpoint_util.py:24-38`,
  `pipeline.py:645`), not highest-iter. Highest-iter glob only in
  `pipeline._resolve_pinned_baseline()` (`pipeline.py:600-640`) -> iter236.
  A human file named `current_net_b8c128_iterN.pth.tar` in `model_data/` would be loaded.

Arena/suite provenance: `diagnostics/human_diag/reports/arena_200.json`
sha256 `b7d36dad...40de`, log `arena_200.log` sha256 `7656837a...af88`, driver
`diagnostics/human_diag/arena_200.py`. 200 games, 49 distinct openings, 150/6/44,
score 153 (0.765), Wilson [0.7016,0.8184], LLR 2.3877, inconclusive.
Search suite: `reports/search/iter235.json` sha256 `ab59e175...b347`, `iter3.json`
sha256 `722ffb5d...a5484`, 120 rows each, suite_hash `09b12c149326ce7c`.
`COVERAGE.md` row H updated to PASS: fixed in `c12275e`; results at
`reports/search/*.json` (earlier traceback in `logs/search.log`).

SPRT: `evaluation/arena.py:302-332` (alpha=beta=0.05 -> bounds +/-2.9444),
LLR `:462`. Run used elo0=0, elo1=8 (p1=0.511511), so 2.3877 is correct; the
"expected ~9.6" assumed H1=0.55 and does not apply.

Admission counts for 2026-10: 316,437 pre-fix (`ANALYSIS:21,47`), 314,739 reconciled
(`ACQUISITION:43`), 311,773 excludes human-vs-bot (`ANALYSIS:47`).
Lambda sweep validates on `validation_shards_u8` (680,951 rows), not account_validation
(`diagnostics/human_diag/lambda_sweep.py:20-37`). lambda=1.0 row exists in
`diagnostics/human_diag/reports/lambda_sweep.json`: mass 0.99572, masked CE 1.07550 vs
0.1 row 1.07364 (delta 0.00186) -> satisfies the D1 rule.

iter1-3 runs: JSON mtimes 16:58:32 / 17:10:14 / 17:25:50 on 2026-11-21. Loss change
(log_softmax, exact CE) is in commit `0f3543d` (22:19:41 same day), so runs used the
working-tree code. Old clamped CE is evidenced by the aborted run in
`run_iter_chunks.log` (`grad norm inf`, step 5,170, CE 18.42 vs true 34.54,
`NUMERICAL_DECISIONS.md:161`). iter1 resumed from that crash point (`run_iter_chunks2.log:24`).

Grad-norm: fields `grad_norm_mean` / `grad_norm_max` (`iteration_{1,2}.json:23-24`) are
NaN for iter1/2 and finite for iter3 (0.7319 / 2.7127). AMP skips counted in logs:
iter1 4 (steps 6310, 7593, 9607, 10807), iter2 5 (3201, 4536, 8276, 11503, 12182),
iter3 final 1 (11144); iter3's aborted attempt had 2 (3201, 6806).
iter3 JSON has `grad_norm_nonfinite: 1`.

Crash saves: cadence 500 optimizer steps (`human_run_config.py:61`); on disk
`crash_resume_iter*` hold 11,499 and 11,999. "5,170 / 8,101" are resume/abort points
(`docs/HUMAN_ONLY_SHARD_PIPELINE.md:155`), not saves. Resume replays by iterating the
loader and `continue`-ing (`trainer.py:708-712`), `sampler_position=None`; no index
slicing. Cost estimate at 0.503 ms/batch data time ~2.6 s for 5,170 batches; the
"~6 min" claim is unverified.

VRAM: `peak_vram_mb` = `torch.cuda.max_memory_allocated()` (`trainer.py:1485`), 259.9 MB
in all three. The "8 GB" is the adapter-reported device total
(`trainer.py:110`, "Auto-detected CUDA (8.0GB VRAM)"), not usage. Throughput:
iter1 6,171 / iter2 4,773 / iter3 7,475 samples/s; per-step timers are equal
(fwd 18.3/18.3/17.8 ms, bwd 29.5/29.5/29.5 ms), and iter3's figure is inflated by
skipped-batch accounting after resume. iter2's slower loop (688.7 s vs 532.6 s) is
unexplained by the step timers -> unverified.

Tests (run `diagnostics/logs/p1_13_pytest.log`, 13 failed / 568 passed / 10 skipped):
4 `test_models` failures = log_softmax contract (D10); 2 `test_columnar` = new column
count (12 vs 14); 3 `test_p3a_regeneration` + 2 `test_phase26` = missing datasets
(`datasets/watkins/book_positions.jsonl`, `datasets/shadow_sprt_validation.jsonl`);
1 `test_finalize_experiment::test_keep_split` = Windows path `C:/r` on Linux;
1 `test_storage_sync` = different status string (`copied` vs `destination-unavailable`).

Disk: `/dev/sdd` 1007G, used 35G, avail 922G (4%). Shards: train 4.1G, validation
735M, account_validation 443M, lr 166M, smoke 14M, both_heldout 6.7M.

## Open questions

1. A10 byte count for iter235 is wrong (11,054,055 measured). Needs user-approved edit.
2. iter2 wall-time anomaly (688.7 s vs 532.6 s) has no logged cause.
3. `test_columnar` / `test_finalize_experiment` / `test_storage_sync` root causes need a
   per-file fix decision (D10 scope is test_models only).
4. Whether the production pointer resolves iter236 via `operational_baseline.json`
   (absent on disk) or the glob fallback: currently the glob (`pipeline.py:600-640`).
