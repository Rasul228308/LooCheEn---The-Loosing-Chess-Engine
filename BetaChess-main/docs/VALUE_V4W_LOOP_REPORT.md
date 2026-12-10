# VALUE_V4W_LOOP report

Date: 2026-12-10. Scope: S3 loop (max 8 rounds / 10 h), S4 diagnostics, S5 read-only audit, S6 summary.
Verdict: **BREAK in round 1** (policy CE). BEST remains V2b. No promotion, no pointer change, no push.

## S3 what ran
- Round 1: 30,000-step plan, 6 segments x 5,000; driver aborted after segment 5
  (`probe 1.447298 above baseline 1.431823 by more than 0.01`).
- The completed seg5 checkpoint was evaluated and arena-tested only after the
  user explicitly chose `Eval seg5 model anyway (Recommended)`; no retrain.
- Checkpoint `round_1/model_data/sfv_v4w_r1_seg05_iter1.pth.tar`
  sha256 `bba21c25b7ac3d5b02bfdbe8a57351152d4fa96fb9ecfb34b6ce865758515235`;
  sidecar sha256 `60778c22c49a95aac58c52f64fcf60895eacebbb3cb312ab36a91268b707faf6`;
  sidecar_steps 5000; probe 1.4472976806640625.
- BEST V2b `sfv_v2b_seg02_iter1.pth.tar`
  sha256 `9514e07a7846db52aa2f7352b670eb8539e5f4c2094b2c4441298ec045ebfcf2`.

## Round table (S4a)

| round | Elo vs BEST [95% CI] | policy CE | value CE (val / const) | AUC | ECE | oracle clean | oracle train | gap | king top-1 | mean P(W/D/L) | clip | steps/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| V2b | 0 (anchor) | 1.422279 | 0.899068 / 0.823273 | 0.7373 | 0.0984 | 0.999570 | n/a | n/a | 0.694061 | 0.382076 / 0.233085 / 0.384839 | UNKNOWN | UNKNOWN |
| r1 | +44.246 [-11.566, +100.059] | 1.433899 | 0.909558 / 0.823273 | 0.7009 | 0.0976 | 0.976035 | 0.563792 | +0.412243 | 0.590205 | 0.382800 / 0.231846 / 0.385353 | 0.0008 | 18.485 |

- Arena r1 vs BEST: 156 W / 26 D / 118 L, score 0.563333; vs random 98 W / 1 D / 1 L (0.985).
- r1 mass drift: win +0.000724, draw -0.001238, loss +0.000514, mean confidence +0.037822.
- Value CE by ply bucket (BEST -> r1), constant in brackets:
  1-10 0.9595 -> 0.9837 [0.7875]; 11-30 0.9072 -> 0.9181 [0.7887];
  31-60 0.8509 -> 0.8577 [0.8224]; 61+ 0.9213 -> 0.9091 [1.1136].
- ECE by the same buckets (BEST -> r1): 0.1032 -> 0.0975, 0.1058 -> 0.1078,
  0.1142 -> 0.0966, 0.1065 -> 0.0878.
- First metric to move: entry probe was already 1.435900 (> BEST 1.431823) at
  segment 0. Human value AUC and policy CE both degraded while held-out oracle
  CE improved; 200k human train CE also rose 0.895739 -> 0.906778. Likely cause:
  representation interference / forgetting from the 10% Watkins-oracle mix,
  not oracle overfitting (oracle train CE 0.563792 is memorization, but human
  train also worsened). Exact cause UNKNOWN.
- S4b not run: decision was BREAK, not DEGRADE/STALL.
- FSF n1000 not run (specified every second round; round 1 is odd).

## Charts (matplotlib, `diagnostics/logs/charts/`)
`v4w_s4_01_elo_vs_best.png`, `v4w_s4_02_elo_vs_full4.png`,
`v4w_s4_03_value_ce_ply.png`, `v4w_s4_04_policy_ce.png`,
`v4w_s4_05_oracle_ce.png`, `v4w_s4_06_reliability.png`,
`v4w_s4_07_clip_steps.png`, `v4w_s4_08_king_top1.png`, `v4w_s4_09_fsf.png`.
Table JSON: `diagnostics/logs/charts/v4w_s4_table.json`.

Search sanity S4d: 100 games BEST vs iter236, 800 reads, tau 0:
88 W / 2 D / 10 L, score 0.89, Elo +363.199, 124.3 s.
BEST `encoding_version` 1 sha `9514e07a...45ebfcf2`; iter236 has no tag
(`None`) sha `ed1a4c64...ba4398b`; loader treats it as base. No promotion.

## S5 audit (read-only, nice 19, no GPU for 5a/5c)

5a books: 82 `.book` files, 2,107,280,912 B, 47,892,666 nodes
(20,532,032 won, 176,947 lost, 27,183,605 unproven, 0 draw). All 82 are PARTIAL.
Proven nodes carrying a child link: 129,904 won + 66,636 lost; terminal proven:
20,402,128 won + 110,311 lost. Certifiable now = 20,708,979 nodes.
Spot re-verify with python-chess: 262 sampled, 223 replayed legally, 223/223
certificate moves legal and child class flipped, 0 bad moves, 0 bad flips;
39/262 failed FEN replay (book parent/move decoding gap) -> those are not certified.
Per-file table: `diagnostics/logs/v4w_s5_book_inventory.csv` (91 rows: 82 books + 9 wintrees).
Wintrees: 9 files, 443,321,479 nodes (header sum), inventory proven win 181,353,678 /
loss 168,141,681, maxdp 79-287; e3c6 hash-verified, 7 structurally OK, easy12/c3e5/f3d5 FAILURE.
Proposed JSONL certificate schema: key, fen, stm, result, best_move, depth,
children, child_keys, proof_type, source, node_index. Export NOT written.

5b LCTB 2/3/4 (own build, 408 MB: 2 pc 72 files / 7,266 B; 3 pc 504 / 1,560,555 B;
4 pc 2,226 / 406,716,885 B). Semantics: exact WDL for side to move, no DTM.
5,000-position check (seed 236, depth 12, node cap 10,000):
`FINAL {'agree': 1059, 'contradiction': 0, 'unresolved': 3941, 'decoder_none': 0}`
(3 pc 500/0/2000, 4 pc 559/0/1941; resolved WDL 526 win / 533 loss).
However one confirmed decoder error:
`8/8/8/8/8/4kp2/8/5K2 b - - 0 1` -> brute force Win (15 nodes), LCTBv1 Win,
own decoder Draw. Second disagreement `8/7K/8/8/6k1/5P2/1n6/8 w - - 0 1`
(LCTBv1 Win, own Draw, brute force unresolved at 3M nodes).
Verdict: **FAIL / not trusted**. Prior V4 `s3_tb_rows` (114,304 rows) used this
decoder; rebuild before any V5 endgame use.

5c Watkins: total unique positions **UNKNOWN** (nodes carry move+links, no
position key; 443,321,479 nodes would need full replay). 30,000-node sample:
14,295 unique keys (47.65%), depth 0-40 (histogram in
`diagnostics/logs/v4w_s5_watkins_summary.json`), labels 14,551 win / 15,449 loss.
Sample overlap: validation 429 keys, account_validation 377, both_heldout 68;
API overlap UNKNOWN.

5d V5 proposal only (`diagnostics/logs/v4w_s5_v5_proposal.json`): 7,680,000 rows,
90% human / 10% oracle; oracle = 384,000 book rows (266,709 unique) + 384,000
endgame rows (114,304 unique, conditional on decoder fix); value weights human
1.0, oracle 0.105; policy 0.25 human / 0 oracle. Splits: book lines minus e3c6,
f3d5_new held out; endgame 20% equivalence held out. 30,000 steps at 18.485
steps/s = 27.0 min train, ~82 min with eval+arena. No run launched.

## Answers
Q1 rounds improved? **NO.** 1 round run, 0 accepted improvements. r1 had a
positive Elo point (+44.246) but its CI includes 0 and it broke policy CE.
Total accepted Elo, BEST vs V2b: **0** (BEST unchanged). vs full4: **UNKNOWN**
(no arena). V2b value CE 0.899068, policy CE 1.422279.

Q2 why stop? **BREAK.** At the final checkpoint validation policy CE 1.433899
> BEST 1.422279 + 0.01 = 1.432279 (margin +0.001620). The driver had already
aborted at segment 5 because probe 1.447298 > 1.441823. Value CE 0.909558 did
not cross the +0.02 break (limit 0.919068). Evidence:
`round_1/decision.json`, `loop_state.json` (`stop_reason=STOP_BREAK`, rounds=1,
stall_count=0), doc line in `docs/SKILL_STATE_VALUE.md`.

Q3 V5 vs longer loop vs RL first? **V5 first, CONDITIONAL on data repair.**
No evidence a longer loop helps: the first 25k steps already regressed policy
and human AUC; more of the same mix is the wrong next spend. RL is last because
it needs trustworthy terminal labels and the endgame decoder currently fails.
V5 should ship **book-only** first; keep the endgame half out until the own
decoder is fixed and a 5,000-position check shows 0 contradictions with a high
resolved fraction.

## UNKNOWN

- Elo vs full4; FSF n1000; LCTB encoded position count; true depth-to-result.
- Watkins total unique positions and full depth histogram; API-eval overlap.
- Exact cause of policy/value regression; whether 5% instead of 10% oracle avoids it.
- 39/262 book certificate FEN replays; whether the 2 LCTB disagreements are decoder bugs beyond the confirmed one.
