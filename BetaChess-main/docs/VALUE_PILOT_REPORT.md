# VALUE_PILOT_SFV — S6 report (2026-12-09)

Status: S6 value + policy + arena DONE. No training, promotion, pointer change, push, download or deletion. G3 clean is primary.

## Step 1 — V3 composition (read-only)

Ids: `beta_chess/data_loader.py:71` SOURCE_CODES; human 6 at :78; oracle 9 at :85; labels :87. No FSF id exists.

- 1a. FSF-labelled rows in V3 = 0 (S2a). V3 = V2b + 0.09% oracle; the FSF label effect was NOT tested.
- 1b. Pool 17,160,769 rows; oracle 15,235 = 0.088778%. Weight: human 17,145,534 x 0.035 = 600,093.69; oracle exact 13,550 x 0.035 = 474.25; unproven 1,685 x 0 = 0. Oracle weight share 0.078967%; human 99.921033%.
- 1c. Stored weight 0.035 for every human and every exact oracle row; unproven 0. `value_weight_scale=28.571428571` (`trainer.py:1014-1015`) makes both effectively 1.0. Oracle rows had no different stored weight. Source audit `sfv_s5_source_audit.log`: V3 `{6: 17145534, 9: 15235}`.

Clean = position key (first 4 FEN fields, halfmove excluded) absent from every V3 training row of any source. Measured clean = **312 of 316**, not 309: the 7 leaked rows collapse to 4 unique keys (depths 1-4, duplicated p1/top_2026-08); 316 - 4 = 312.

## Step 2 — S6 value and policy

G3 definition: held-out oracle exact-label value score on clean 312 (primary) and all 316 (secondary). CE lower-better; sign/AUC higher-better. G3 pass = CE <= V2b 0.679921 and sign >= V2b 0.9776.

Model sha256: full4 `f0f958a1...502721`; V0 `4b2296f2...6d312f0`; V1 `9797d2d7...d1a5b3d`; V2b `9514e07a...45ebfcf2`; V3 `9e1e5e90...be71de91f`.

| pilot | G1 const buckets | G2 policy val CE (delta) | G3 clean 312 CE / sign | G3 all 316 CE / sign | G4 Elo [CI] | overfit gap |
|---|---|---|---|---|---|---|
| full4 | FAIL | 1.425459 (ref) | 0.669328 / 0.9872 | 0.671611 / 0.9842 | 0 (anchor) | -0.003695 |
| V0 | FAIL | 1.422599 (-0.002860) PASS | 0.685600 / 0.9776 | 0.687540 / 0.9778 | -17.4 [-51.4, +18.5] | -0.003168 |
| V1 | FAIL | 1.420350 (-0.005109) PASS | 0.678112 / 0.9840 | 0.679724 / 0.9842 | -9.3 [-45.5, +26.7] | -0.003220 |
| V2b | FAIL | 1.422279 (-0.003180) PASS | 0.679921 / 0.9776 | 0.681617 / 0.9778 | +71.6 [+34.9, +108.8] | -0.003329 |
| V3 | FAIL | 1.419813 (-0.005646) PASS | 0.701175 / 0.9712 | 0.703342 / 0.9715 | +54.9 [+19.7, +91.2] | -0.003016 |

Overfit gap = train200k CE - validation CE. Validation value CE: full4 0.901960, V0 0.904366, V1 0.900554, V2b 0.899068, V3 0.906361. King top-1 (3,553): 0.5820 / 0.7019 / 0.6907 / 0.6941 / 0.6062. G2 passes all (<= +0.003).

G1: NO model beats the constant in 1-10, 11-30, 31-60; only 61+ beats it. S3 thresholds (0.793008 / 0.794362 / 0.834330 / 1.174856) are below every CE and withdrawn as gate values.

Per-ply validation (CE / constant / AUC / ECE / sign):
full4 1-10 0.960675/0.787534/0.5812/0.1098/0.5417; 11-30 0.910099/0.788678/0.7106/0.1070/0.6307; 31-60 0.855090/0.822418/0.8094/0.1089/0.7045; 61+ 0.922551/1.113647/0.7766/0.0950/0.6335.
V0 1-10 0.962932/0.787534/0.5806/0.1064/0.5410; 11-30 0.912736/0.788678/0.7110/0.1062/0.6316; 31-60 0.856446/0.822418/0.8108/0.1147/0.7048; 61+ 0.929227/1.113647/0.7781/0.1024/0.6257.
V1 1-10 0.960958/0.787534/0.5801/0.1046/0.5391; 11-30 0.909244/0.788678/0.7121/0.1047/0.6322; 31-60 0.851896/0.822418/0.8130/0.1144/0.7073; 61+ 0.922161/1.113647/0.7828/0.1031/0.6313.
V2b 1-10 0.959527/0.787534/0.5800/0.1032/0.5393; 11-30 0.907206/0.788678/0.7124/0.1058/0.6324; 31-60 0.850876/0.822418/0.8136/0.1142/0.7080; 61+ 0.921255/1.113647/0.7851/0.1065/0.6345.
V3 1-10 0.963959/0.787534/0.5836/0.1086/0.5417; 11-30 0.916503/0.788678/0.7167/0.1061/0.6353; 31-60 0.859709/0.822418/0.8155/0.1206/0.7085; 61+ 0.918148/1.113647/0.7910/0.1056/0.6504.

Label bug (report only; no retrain, no deletion): `beta_chess/oracle_mix.py:28` keys wdl_stm on (classification, side_to_move) although classification is already relative to STM. Every black-to-move row is inverted; 1,301 of 2,710 exact positions (~48%, 6,505 rows) were wrong in V3. Correct map: won +1, lost -1, unproven None (`sfv_s6_oracle_eval_build.py:17` `wdl_stm_corrected`). V3 is worst on G3 despite best policy CE.

Label parity (`sfv_s6_label_parity.log`, seed 235): 500 random book rows, 0 mismatches (234 with move evidence, 266 label-only); 500 random Watkins nodes, 480 inline-child verified (243 win / 237 loss), 15 leaf + 5 transposition cuts unverifiable, 0 mismatches.

## Step 2c — Arena (flags OFF)

Launcher PID 422028, script 422030, python 422036; order V2b, V1, V3, V0 vs full4; 300 games/pairing, 400 reads, 150 openings x both colours, seed 235, 4 workers. All rc=0; chain 19:32:31-19:59:04 +08:00. BT combine: 1,200 games, 1,532.5 s, 2,819 games/h, 1,000 bootstraps, anchored full4 = 0 (`sfv_s6_arena_tournament.json` sha256 `651cebb52b14064d`).

| pilot | W/D/L | score | Elo [95% CI] | SPRT (H1=8) |
|---|---|---|---|---|
| V2b | 164/33/103 | 0.6017 | +71.6 [+34.9, +108.8] | LLR 1.325 inconclusive |
| V1 | 129/34/137 | 0.4867 | -9.3 [-45.5, +26.7] | -0.264 inconclusive |
| V3 | 151/45/104 | 0.5783 | +54.9 [+19.7, +91.2] | 1.003 inconclusive |
| V0 | 128/29/143 | 0.4750 | -17.4 [-51.4, +18.5] | -0.425 inconclusive |

## Step 3 — Oracle inventory (read-only; names only, no big file opened whole)

| source | path | size | format | count (method) | label semantics | STM | dedupe | guard |
|---|---|---|---|---|---|---|---|---|
| opening book | `datasets/opening_book/book_positions.jsonl` | 846,165 B | JSONL, 12 lines | 3,363 rows; 3,026 exact WDL | classification relative to STM: won +1 / lost -1 / unproven | explicit | 3,363 keys | book |
| Watkins win-trees | `datasets/opening_book/` 9 files | 2.6 GB | binary 6 B/node | 443,321,479 nodes (header sum); unique UNKNOWN; sample 106,360 | proven win/loss for STM; odd depth win / even loss; exact; best move = winning child | STM | sample only | oracle |
| LCTB endgames | `/home/youpiter/work/watkins/LOSINGv1/LCTBv1` | 7,255 + 1,536,056 + 402,565,295 B | encoded LCTB + FLAT | positions UNKNOWN (encoded) | dWIN / dDRAW / dLOST0 for STM; exact; depth UNKNOWN | STM | UNKNOWN | solved |

Overlap (position key): book vs validation 12,181 rows / 110 keys; account_validation 7,137 / 84; both_heldout 100 / 12; API UNKNOWN. Watkins sample vs 4,000,000-row human SAMPLE: 399 keys (sample, not full pool). LCTB UNKNOWN. `/home/youpiter/work/BOOKS` empty. Depth/pieces: book 1-52; Watkins sample 1-65 / 4-32 pieces (DFS-biased shallow); LCTB UNKNOWN.

Leak-free splits: book by line, train 11 lines = 3,047 positions / 15,235 rows at cap 5; after dropping keys in validation/account_validation/both_heldout = 2,932 positions / 14,660 rows; holdout f3d5_new 316 (312 clean). Watkins by tree/family: train 8 trees (430,757,147 nodes), holdout f3d5_new.proof (12,564,332 nodes); exact key+symmetry dedupe needed because trees transpose. LCTB by file hash 80/20; key+mirror/colour dedupe.

## Step 4 — V4 proposal (written as proposed; not run)

V4 = V2b settings (weight 1.0, per-game weighting) + real oracle share, 15,000 steps from full4 + sidecar. Endgames are NOT usable until the LCTB decoder and label semantics are verified, so the real mix is book rows (2,932 unique, 14,660 at cap 5) + Watkins rows for the remainder. 5% / 10% / 20% of the final pool:

| share | oracle rows | book rows / uniq | Watkins rows | Watkins uniq needed (cap 5) | available |
|---|---|---|---|---|---|
| 5% | 902,397 | 14,660 / 2,932 | 887,737 | 177,548 | 430,757,147 nodes (uniq UNKNOWN) |
| 10% | 1,905,059 | 14,660 / 2,932 | 1,890,399 | 378,080 | 430,757,147 nodes (uniq UNKNOWN) |
| 20% | 4,286,384 | 14,660 / 2,932 | 4,271,724 | 854,345 | 430,757,147 nodes (uniq UNKNOWN) |

Max 5 repeats per position. Source ids 9 oracle (Watkins), 2 book; 3 solved (LCTB) only after the decoder. One narrow override per source (`SFV_ALLOW_ORACLE`, `SFV_ALLOW_BOOK`, `SFV_ALLOW_SOLVED`, one-hot), each with a test. Gates G1-G5 plus G6 held-out opening-line exact accuracy and G7 held-out endgame exact accuracy, by phase. Risk gates: policy regression <= 0.003; human held-out value loss not worse than V2b 0.899068. Time at 18.1 steps/s: 828.7 s = 13.8 min training, ~18-20 min per variant with eval. Risk: book/endgame positions are not distributed like human play-time positions; human validation + both_heldout gates protect that, G6/G7 probe the oracle distribution.

## Step 5 — Answers

Q1. YES. Value: V2b (weight 1.0 + per-game) val CE 0.899068 beats V0 0.904366. Arena: V2b +71.6 Elo [+34.9, +108.8] vs full4, V0 -17.4 [-51.4, +18.5]. V2b beats V0 on both.

Q2. V3 vs V2b is NOT a test of the oracle or of FSF labels: V3 had a 0.09% oracle share and 0 FSF rows, and its oracle labels were inverted. V3 is worse on G3 (CE 0.701175 > 0.679921; higher CE is worse, sign 0.9712 < 0.9776) and on validation value CE (0.906361 > 0.899068).

Q3. CONDITIONAL YES for V4 with a real share, using book + Watkins only. 10% needs 378,080 Watkins unique at cap 5; 5% needs 177,548. LCTB/endgames stay out until the decoder is proven. Split: 2,932 clean book positions (14,660 rows) + 8 Watkins trees; hold out f3d5_new 316 / 312 clean.

UNKNOWN: LCTB decoded count and depth-to-result; Watkins total unique positions and deep histogram; API and held-out-account overlap for book/Watkins/endgames; V4 wall time.

Artifacts (sha256 short): value `2aeae9be1790f951`; oracle-corrected `c1f669a8395830bf`; policy `6d294b2a58457b3f`; inventory `97c78005a3d91420`; holdout build `24c0e8f279d9b0fe`; book split `2b3864e0f3113be0`; book overlap `eaaf2e50e3bd9d74`; policy log `195226bbafe2bb3e`; arena `651cebb52b14064d`; parity `118f565e4e8ad9a1`; V4 arithmetic `6faaa511e88e0370`.
