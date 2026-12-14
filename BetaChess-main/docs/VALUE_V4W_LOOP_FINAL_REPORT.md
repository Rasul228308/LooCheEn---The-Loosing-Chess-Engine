# VALUE V4W loop final report (round 4+ continuation, 2026-12-14)
Scope: continue `v4w` from `docs/VALUE_V4W_SESSION_REPORT.md` (BEST r3): r3 +60.836 Elo vs r2,
+88.739 vs V2b, +128.290 vs full4; king .531382; policy CE 1.419251; human value CE .896860;
oracle CE .602953/.569271/1.016977/1.017917. No push/promotion/pointer/flags/downloads.
Do-not-touch files unchanged. Prior cutoff 2026-12-13 21:03Z; continuation 23:02:56Z to stop 09:25:39Z.
## A. Result and timeline (UTC)
Final BEST: `v4w_r5` `48ee23eaad3d24e2d85dc5e2e0b87c0d0af225a6a156365777635eb6c2c83ff1`.
Rounds 4-6 completed; round 7 broke on model divergence in segment 1. Stop: `BREAK_RUNTIME`.
No control round. No process left running.
| UTC | event |
|---|---|
| 12-13 23:02:56 | round 4 start (BEST r3 `30a853718441`); data 23:03-23:20; train 23:20-23:55 |
| 12-14 00:12:54 | round 4 STALL (-26.689); round 5 start |
| 00:34:07 | round 5 seg 0 done; 00:34:26 false BREAK on skipped non-finite grad norm log |
| 00:54:14 / 01:04:22 | watchdog restart attempts refused: `loop already stopped: BREAK_RUNTIME` |
| 01:14:31 | watchdog exits at restart limit; loop idle until manual resume |
| 01:14-06:40 | 5h25m50s idle gap (cause UNKNOWN; no training) |
| 06:40:21 | stop cleared; resume; stale `--start-round 4` bug fixed (`d7a36f1`) |
| 06:41:26 | round 5 resumes from seg 0 checkpoint; low-util false FAILs 06:52:15, 07:02:27 (`b9b4760`) |
| 07:24:18 | round 5 seg 5 done; arena 567.4s; 07:44:49 IMPROVE (+10.426), BEST r5 |
| 07:44:49 | round 6 start; train 08:01-08:43; arena 342.6s |
| 08:59:06 | round 6 STALL (-0.0, stall=1); round 7 start |
| 09:14:42 | round 7 train start; 09:20:29 seg 0 done (probe 1.417266) |
| 09:25:39 | seg 1 trained 281.8s; probe 1.427225 > baseline 1.413790 + 0.01 -> ABORT rc=7 |
| 09:25:39 | loop done `BREAK_RUNTIME`; 09:41:29/09:51:37 watchdog restarts refused |
| 10:01:46 | watchdog restart limit reached, exits; 10:38 report written |
## B. Per-round table
| round | decision | Elo vs BEST [95% CI] | W/D/L | vs random | king top-1 | policy CE | value CE | oracle train/same/f3d5/book | clip | steps/s |
|---|---|---|---|---|---|---|---|---|---|---|
| V2b | anchor | 0 | - | UNKNOWN | .694061 | 1.422279 | .899203 | UNKNOWN/.576140/.998708/.999570 | UNKNOWN | - |
| r1 | BREAK | +44.246 [-11.57,+100.06] | - | 98/1/1 .985 | .590205 | 1.433899 | .909558 | .563792/UNKNOWN/.975301/.976035 | .0008 | 18.485 |
| r2 | IMPROVE | +41.894 [-13.87,+97.66] | - | 98/0/2 .980 | .576414 | 1.425380 | .906228 | .559241/.555762/1.006327/1.006739 | ~.72-.73 | 19.521 |
| r3 | IMPROVE | +60.836 [+4.626,+117.047] | 170/12/118 | 98/0/2 .980 | .531382 | 1.419251 | .896860 | .602953/.569271/1.016977/1.017917 | .7714 | 19.651 |
| r4 | STALL | -26.689 [-82.218,+28.840] | 129/19/152 | 100/0/0 | .546017 | 1.408292 | .895490 | .590340/.557095/1.000102/1.001400 | .8054 | 18.235 |
| r5 | IMPROVE | +10.426 [-44.965,+65.818] | 145/19/136 | 100/0/0 | .549676 | 1.406465 | .891368 | .632611/.563187/1.007579/1.008249 | .8104 | 12.401 |
| r6 | STALL | -0.0 [-55.367,+55.367] | 141/18/141 | 100/0/0 | .538700 | 1.411499 | .895345 | .590526/.564202/.996159/.996913 | .8340 | 11.765 |
| r7 | BREAK_RUNTIME | not run | - | - | - | - | - | - | - | 17.740 (seg1) |
r1/r2 rows are prior-report values (r1 Elo vs V2b; r2 Elo vs V2b/BEST then).
r4 `arena_fsf` 106W/6D/188L score .3633; r5/r6 had no FSF rung (every 4th round).
Final FSF rung for r5 not run because stop starts with `BREAK`; status UNKNOWN.
## C. Elo ladder
- V2b anchor 0. r1 +44.246 vs V2b, BREAK (not accepted). r2 +41.894 vs V2b (BEST r2).
- r3 +60.836 vs r2; +88.739 vs V2b; +128.290 vs full4 (prior report).
- r4 -26.689 vs r3 (STALL). r5 +10.426 vs r3 (IMPROVE, BEST r5; direct vs V2b/full4 UNKNOWN).
- r6 -0.0 vs r5 (STALL, stall=1). r7 no arena. Chain Elo is not additive.
## D. Charts (ASCII; numbers from table)
Elo point estimate vs current BEST:
```
r1  +44.2 |█████████████████
r2  +41.9 |████████████████
r3  +60.8 |████████████████████████
r4  -26.7 |██████████           (negative)
r5  +10.4 |████
r6    0.0 |
```
Policy CE (lower better) / human value CE / king top-1:
```
        V2b   r3     r5     r6
policy 1.4223 1.4193 1.4065 1.4115
value  .8992  .8969  .8914  .8953
king   .6941  .5314  .5497  .5387
```
Oracle CE did not track Elo: V2b .../.5761/.9987/.9996; r2 .5592/.5558/1.0063/1.0067;
r1 .5638/.../.9753/.9760; r3 .6030/.5693/1.0170/1.0179.
## E. Stop reason (exact)
Round 7 segment 1: `[full5] segment=1 probe_ce=1.427225`.
Gate `diagnostics/full_run5_driver.py:530`: `if probe_ce > baseline + 0.01:` ->
`ABORT: probe 1.427225 above baseline 1.413790 by more than 0.01` (rc=7).
Loop: `STOP BREAK_RUNTIME: train failed round 7 seg 1 rc=7`.
Baseline = BEST r5 probe CE 1.413789624; delta +0.013435 (> 0.01).
No NaN/Inf loss, CUDA/OOM, bad sidecar, vs-random/CE hard limit reached.
Watchdog saw no PID, tried twice; driver refused because `stop_reason` was set.
## F. Control round
NOT RUN. Rule: control only when `stall_count == 2`. History: r4 STALL (stall 1)
-> r5 IMPROVE reset 0 -> r6 STALL (stall 1) -> r7 broke before another STALL.
State `control_done=false`, `control_pending=false`. All r4-r7 rounds used oracle
rows (`control=0 oracle=1`); causal effect of oracle rows remains UNKNOWN.
## G. Section 7 findings (`docs/V4W_CONSIDERATIONS.md`)
7.1 King top-1 is a real preference shift, not a tie artifact. Validation king rows 3,553;
queen+king legal tie 2,155/3,553 = 60.66%. Sample 2,000 king rows: V2b top1 .6930 /
tie-restricted .6264 / king_mass .54157; r3 .5345/.4355/.44546. Tie-free promotion mass
and tie-restricted top-1 both fall; queen mass rises.
7.2 Search: validation legal 1=30.442%, 2=10.358%, 3=4.967%, <=3 45.767%. Arena r3
14,982 plies: 1=38.019%, 2=9.338%, 3=4.238%, <=3 51.595%; forced_root_shortcuts=0.
Single-legal code clamps to 1 sim, but `config.py:75 forced_root_fast_path=False`
(key absent settings.json). Proposal: enable -> ~38% arena read saving; 2-3 legal
early stop upper bound 13.6% extra; TT exists (`native_core/src/tt.rs`), no DAG merge.
Arena reads 400 (`diagnostics/v4w_loop.py:69`, `evaluation/arena_tournament.py:42`).
No 15,000-read setting found in repo grep -> production setting UNKNOWN.
7.3 Oracle CE vs Elo: V2b 0, same .576140, f3d5 .998708, book .999570; r1 +44.246,
train .563792, f3d5 .975301, book .976035; r2 +41.894, .559241/.555762/1.006327/1.006739;
r3 +60.836, .602953/.569271/1.016977/1.017917. No oracle metric tracks Elo; r3 higher
Elo but worse CE than r2. Control not run.
7.4 Memory (train 23:21Z): driver RSS 423/PSS 315 MB; trainer RSS 1964/PSS 1775 MB
(anon 1416, file 282, private 1493, shared 263, RssFile 471, VmLck 0); two DataLoader
workers RSS 1685/1690, PSS 1417/1422, anon 1283/1288, RssFile 390/390. RSS sum 5762
vs PSS 4928 MB = 834 MB shared accounting, not duplicated pool. `num_workers=2`;
KL model 10.5 MB once; duplicate `values`/`q_values` same file and `sources` list +
`source_codes`. Reductions/worker: drop sources ~137 MB, lazy moves_left 68.6, single
values map 68.6, skip int8 copy 17.1. Arena PSS UNKNOWN.
7.5 Removed 19 old pre-pretraining reports; manifest `docs/REMOVED_REPORTS_MANIFEST.md`;
commit `cbb2f8e`; untracked prior files untouched.
7.6 Books: 82 files / 47,892,748 nodes; 262 sample: 223 OK, 39 fail all
`orphan_via_parent` (34 duplicate move in chain, 5 other illegal). Repair proposal:
child/sibling DFS replay; not implemented; books blocked.
7.7 LCTB fresh 5,000: agree 1059, contradiction 0, unresolved 3941, decoder_none 0,
895.1s; 3-piece 471/0/2029, 4-piece 588/0/1912. KPK both STM conventions = Win; prior
Draw claim not reproduced. Parity not passed -> endgames/books blocked.
7.8 Watkins 9 trees, 443,321,479 header nodes; 100k/tree unique:
27,556/11,485/25,503/30,030/17,515/4,254/14,100/15,601/14,757. CSVs
`docs/v4w_watkins_unique_depth.csv` + by_depth; full exact counts UNKNOWN.
## H. Answers
- Loop continued last report: yes, rounds 4-6 completed; round 7 aborted in training.
- BEST improved? r3 -> r5 +10.426 Elo (CI [-44.965,+65.818], includes 0) under point
  Elo rule; accepted. r6 neutral (STALL); r4 negative.
- Validation r3 -> r5: policy CE 1.419251 -> 1.406465; human value CE .896860 ->
  .891368; king .531382 -> .549676; oracle train CE worsened .602953 -> .632611.
- Stop cause? probe-CE drift round 7 seg 1 (+0.013435 > +0.01 gate), rc=7,
  `BREAK_RUNTIME`; not parser/watchdog bug. No auto-resume beyond stop.
- Control? No (needs stall_count 2; never reached).
- Fixes? false grad-norm BREAK (`8514736`), resume-round bug (`d7a36f1`), low-util
  false FAIL (`b9b4760`), watchdog descendant scan (`eeaffa9`); tests 11 passed.
  Do-not-touch list unchanged.
- Artifacts: `diagnostics/human_only_run/value_pilots/v4w/` state/log/health/ALERT.
## I. UNKNOWN
- Direct r5/r6 Elo vs V2b and full4; final FSF rung for r5 (not run).
- Causal effect of oracle rows (control round never triggered).
- Exact cause of 01:14-06:40 idle gap (no training; no traceback found).
- Arena worker PSS during live arena snapshot in 7.4.
- Production 15,000-read setting (no such setting found in repo grep).
- Exact full Watkins unique-position counts (443M nodes not fully replayed).
- Whether round 7 could have recovered if training continued after seg 1 abort.
## J. CHECK RUN (<=15 lines)
```
CHECK RUN: V4W round-4+ continuation | 2026-12-14 10:38Z
rounds: r4 STALL -26.689 | r5 IMPROVE +10.426 | r6 STALL -0.0 | r7 BREAK_RUNTIME
BEST: v4w_r5 48ee23eaad3d24e2d85dc5e2e0b87c0d0af225a6a156365777635eb6c2c83ff1
r5: 145W/19D/136L vs r3 CI [-44.965,+65.818]; vs random 100-0
r5 validation: policy CE 1.406465 | value CE .891368 | king .549676
r5 oracle CE: train .632611 / same .563187 / f3d5 1.007579 / book 1.008249
stall=1, degrade=0, control_done=false, control_pending=false
stop: BREAK_RUNTIME round 7 seg 1 | probe 1.427225 > baseline 1.413790 + 0.01 (rc=7)
health: 40 lines (19 OK / 11 WARN / 10 FAIL); watchdog exit at limit
watchdog: 8 restart alerts; final two refused because stop_reason set
processes: none alive | disk free 88.16 GB at last health (10:01:46Z)
tests: 11 passed; commits through b9b4760 plus final report commit
deliverables: docs/VALUE_V4W_LOOP_FINAL_REPORT.md, docs/V4W_CONSIDERATIONS.md
```
