# AGENT_STATE (resumable state, condensed)

Git root: `/home/youpiter/work/betachess`. Detail lives in `docs/*` and `diagnostics/logs/*`; this file keeps only what a fresh session needs.
Update at the end of every phase. No decision counts as approved unless the user wrote it. Silence is not approval.

## Hard rules
- A1 no run / push / delete / promotion without written approval. A2 files stay in repo.
- A3 do-not-touch: `tools/diagnostics_orchestrator.py`, its tests, `docs/diagnostics_orchestrator_gaps.md`, `config.py`, `tools/README.md`.
- A10 never move/overwrite iter235, iter1/2/3, production iter236.
- Gates (exact phrases): `APPROVE BUILD <months>`, `APPROVE DOWNLOADS <months>`, `APPROVE MERGE <id>`, `APPROVE TRAIN V5 <share>`. Downloads closed.
- Free disk floor: `/mnt/c` >= 25 GB. Production pointer: iter236 via glob fallback (`pipeline.py:597-640`); `operational_baseline.json` absent. No promotion or pointer change has happened.

## Approved settings (D1-D15, 2026-11-22)
- legal_mass_lambda 1.0. Train on 100% of rows; validation 680,951 rows stays held out. Save last; no early stop/EMA.
- Probe: 20,000 seeded validation rows every 5,000 steps; abort only on NaN or probe CE above step-0 baseline at 2 consecutive probes after step 5,000.
- Optimiser: AdamW wd 0.01, LR 3e-4 constant (one 250-step warmup in first run only), clip 1.0, batch 256, AMP. Steps = floor(passes*rows/256/1000)*1000.
- Resume sidecar: optimizer + GradScaler + scheduler + sampler position beside the checkpoint. Sampler: `BlockShuffleSampler` (512-row chunks).
- Arena/SPRT: H0=0, H1=8 Elo, alpha=beta=0.05; default arena = 150 validation openings x both colours, 400 reads, tau 0.5 for 8 plies, Bradley-Terry Elo, Wilson CI.
- New months: exclude human-vs-bot games, held-out accounts (bucket 0/20), API gids (22,846 IDs + 50 accounts); casefold account matching; encoding v1.
- Deferred: D5b sampler restore, D11 root-script deletions. Human checkpoints stay in `diagnostics/human_only_run/model_data/` (D15).

## Checkpoints (sha256 short)
| Name | sha256 |
|---|---|
| iter235 | b20d78c1...a49d88 |
| iter236 (production, pinned) | ed1a4c64...4398b |
| human iter1 / iter2 / iter3 | 2c3ce6e3...b932 / 79b18641...bfbd / cd47a2ba...b0597 |
| full1 | ed1655a6...4918d6 |
| full2 | da5fd38a...430270 |
| full3 | 40c6034a...e5b585 |
| full4 (human reference) | f0f958a1...502721 |
| V2b (BEST) | 9514e07a...45ebfcf2 |
Pitfall: `model_data/current_net_trained8_iter3.pth.tar` is NOT human iter3; wrong-checkpoint load once corrupted an eval.

## Data
- Regular P1 pools built and verified: 2026-10, 2025-11, 2025-12, 2026-01..06, 2026-07/08/09 (about 4.4M rows each, 5.5 GB each). Top strata v2 built for 2025-11, 2026-10, 2026-07/08/09 (2025-12..2026-06 built later).
- Integrity gates every pool: rows == manifest == JSONL == mask; duplicate legal 0; gid overlaps 0; held-out/bot/frozen 0. Verifier: `tools/human_preflight/monthly/verify_pool.py`.
- `postfilter_monthly_p1.py --rebuild-report` exists (commit 8aed436). `--out` paths are resolved (commit 8c245e2).
- Value-pilot human pool: `datasets/human_antichess_preflight/prepared/monthly_p1_2026-10_optionB/` (and V3 pool 17.16M rows).

## Training history (all human-only, from iter235 unless stated)
| Run | Rows / steps | Result |
|---|---|---|
| pilots A/B (top multiplier 1.0 vs 2.0) | 9.05M / 70k | TIE, keep 1.0 |
| full1 | 26.4M / 206k | +127 Elo vs iter235 (BT) |
| full2 (3 months) | 13.1M / 51k | +28 vs full1 (CI includes 0) |
| full3 (2026-03) | 4.5M / 17k | +16 vs full2; king top-1 dropped 0.669 -> 0.575 (forgetting) |
| full4 (2026-04..06) | 13.5M / 52k | +21 vs full3; +197 vs iter236 (SPRT accept H1); king top-1 0.582 |
| full5-lite B | 12.97M / 50k planned | FAILED at step 15k (probe abort, Elo -17 vs full4) |
Search diagnostics (`docs/PLAY_STRENGTH_DIAG.md`): full4 MCTS 400 vs random 98/1/1; policy argmax -594 Elo vs MCTS 400; value q=0 -335 Elo; MCTS 1600 beats 400 (-311); vs Fairy-Stockfish n1000: 400 reads 0.090, 1600 reads 0.268. Value CE 0.9020 vs constant 0.8233.

## Value pilots (VALUE_PILOT_SFV, S6, 2026-12-09)
- Arms from full4, 15,000 steps: V0 value weight 0.035; V1 0.3 + per-game; V2b 1.0 + per-game; V3 = V2b + 0.09% oracle rows (labels inverted by bug).
- Arena vs full4 (300 games each): V2b +71.6 [+34.9,+108.8], V3 +54.9 [+19.7,+91.2], V1 -9.3, V0 -17.4. Value weight (not data) moved strength.
- Validation value CE: V2b 0.8991, V1 0.9006, V0 0.9044, V3 0.9064, full4 0.9020. King top-1 (3,553 rows): V0 0.702, V2b 0.694, V1 0.691, V3 0.606, full4 0.582.
- Label bug fixed in design: `oracle_mix.py:28` inverted black-to-move; correct map is class (already STM-relative): won +1, lost -1. Parity test 0 mismatches (book 500, Watkins 480).
- G3 held-out oracle clean-312 / all-316: CE lower is better; sign/AUC higher is better.

## Oracle sources
- Book JSONL `datasets/opening_book/book_positions.jsonl`: 3,363 rows (3,026 exact); holdout line `f3d5_new` (316 rows, 312 clean). Books: 82 files, 47.9M nodes, 20.7M certifiable; 39/262 spot checks fail FEN replay (unfixed).
- Watkins: 9 trees, 443,321,479 nodes, proven win/loss for STM; train 8 trees, held-out `f3d5_new.proof`. A 30k-row sample had 14,295 unique positions (many duplicates); total unique UNKNOWN.
- LCTB endgames 2/3/4 (404 MB): decoder FAIL (`8/8/8/8/8/4kp2/8/5K2 b - - 0 1`: brute force Win, decoder Draw). Do not use until fixed and verified.
- Overlap of oracle sources with API/held-out sets: UNKNOWN.

## VALUE_V4W_LOOP (2026-12-10..11)
- Round 1 (V2b + 10% Watkins rows, human policy weight 0.25, oracle policy 0): stopped at 25,000/30,000 steps by probe 1.447298 > 1.441823. Candidate `bba21c25...8515235`; BEST stays V2b.
- Vs V2b: arena 156/26/118, +44.2 Elo [-11.6,+100.1]; policy CE 1.4339 (+0.0116); human value CE 0.9096 (+0.0105); king top-1 0.590 (-0.104); oracle held-out clean CE 0.9760 (V2b 0.9996); oracle train CE 0.564; vs random 98/1/1; clip 0.0008; 18.5 steps/s.
- Likely cause: policy drift (policy weight 0.25, no anchor). Oracle gap is cross-tree generalization, not memorization (each position used once).
- Round 2 prompt written (not yet run): human policy 1.0 / value 1.0; oracle value 3.0, oracle policy 0.1 on WON rows only (winning moves), KL anchor 0.3 to frozen V2b on oracle rows. `diagnostics/v4w_round_data.py` has Watkins policy-target code (UNTESTED); loss code, driver update and loop launch NOT done. An earlier agent report `docs/VALUE_V4W_LOOP_R2_REPORT.md` is INVALID (describes round 1).
- Other: BEST vs iter236 search sanity 88/2/10 (+363 Elo). Charts `diagnostics/logs/charts/v4w_s4_01..09*.png`. Report `docs/VALUE_V4W_LOOP_REPORT.md`. Commit bbd3397.

## Next steps
1. Run round 2 per the loop prompt: tests -> loss recipe -> data -> driver -> launch. Decision rule: arena Elo point > 0 = IMPROVE; two non-positive = stop; CI entirely below 0 = stop.
2. Background, low priority: fix book FEN replay, LCTB decoder, count Watkins unique positions.
3. V5 (books/endgames) only after fixes pass parity tests; needs `APPROVE TRAIN V5 <share>`.

## Open questions
Production pointer uses the glob fallback; non-D10 test failures need a per-file decision; P1 keeps 126 human-vs-bot train games (0.07%); iter2 wall-time anomaly unexplained; Elo of the loop BEST vs full4 not measured in the loop.

## 2026-12-14 final V4W status (session close)
- BEST = v4w_r3 sha256 `30a853718441f4d3d574fc3afa6b87ea1f5343d4099a19f0b7a261663244725f`.
- Elo: +88.739 vs V2b [31.573,145.906]; +128.290 vs full4 [69.141,187.439]; 300 games each.
- Rounds: r1 BREAK (policy drift), r2 IMPROVE +41.9 vs V2b, r3 IMPROVE +60.8 vs r2.
- King top-1: V2b .6941 -> r1 .5902 -> r2 .5764 -> r3 .5314 (WARN, not break).
- No promotion; pointer unchanged. See docs/VALUE_V4W_SESSION_REPORT.md.
