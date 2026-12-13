# VALUE_V4W session report (2026-12-11..14, final)

Scope: finish running work, re-score round 3 after the baseline-cache bug,
inference ladders, background audit status. No new training. No push.
No promotion, no pointer changes, no deletions.

## A. Timeline (UTC / CST = UTC+8)

| UTC | CST | event |
|---|---|---|
| 12-11 12:26 | 20:26 | round-2 data build launched |
| 12-11 ~12:38 | ~20:38 | FAIL: only 407,964 unique oracle rows (<768,000); fixed to reuse |
| 12-13 10:50 | 18:50 | round-2 rebuild; 11:05 gates PASS (768,000 oracle, 6,912,000 human) |
| 12-13 13:33 | 21:33 | round-2 train start |
| 12-13 14:17 | 22:17 | round 2 IMPROVE accepted (BEST=v4w_r2) |
| 12-13 14:17 | 22:17 | round-3 train start |
| 12-13 15:02 | 23:02 | round-3 train done (6/6 checkpoints) |
| 12-13 15:11 | 23:11 | WSL reboot; loop killed mid checks; no code crash |
| 12-13 18:35 | 02:35 | checks resumed; 18:49 false BREAK (king vs V2b baseline) |
| 12-13 18:49 | 02:49 | baseline-cache fix + state repair start |
| 12-13 20:29:36 | 04:29:36 | round-3 re-score start |
| 12-13 20:44:36 | 04:44:36 | round 3 IMPROVE (+60.8 Elo); CAP_ROUNDS |
| 12-13 20:46 | 04:46 | inference arenas start |
| 12-13 21:03 | 05:03 | inference arenas done |

Idle gaps >30 min: 12-13 11:05-13:33 (pause, 2h28m);
15:11-18:35 (reboot/pause, 3h24m); 18:49-20:29 (bug fix, 1h40m).
One silent loop death after launch 20:29 (no traceback, no OOM line);
relaunched with setsid at 20:31, no recurrence.

## B. Progress table

| run | sha256 (12) | opt steps | Elo vs BEST [95% CI] | vs V2b | vs full4 | king top-1 | policy CE | value CE (100k) | oracle CE train / same / f3d5 / book | vs random | clip | decision |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| V2b | 9514e07a7846 | 15000 hist. | anchor | 0 | +71.6 prior | .694061 | 1.422279 | .899203 | UNKNOWN / .576140 / .998708 / .999570 | UNKNOWN | UNKNOWN | anchor |
| r1 | bba21c25b7ac | 25000 | +44.246 [-11.57,+100.06] | +44.246 | UNKNOWN | .590205 | 1.433899 | .909558 | .563792 / UNKNOWN / .975301 / .976035 | 98/1/1 .985 | .0008 | BREAK |
| r2 | cae618d8624a | 5000 bnd | +41.894 [-13.87,+97.66] | +41.894 | UNKNOWN | .576414 | 1.425380 | .906228 | .559241 / .555762 / 1.006327 / 1.006739 | 98/0/2 .980 | ~.72-.73 | IMPROVE |
| r3 | 30a853718441 | 5000 bnd | +60.836 [+4.63,+117.05] | +88.739 [+31.57,+145.91] | +128.290 [+69.14,+187.44] | .531382 | 1.419251 | .896860 | .602953 / .569271 / 1.016977 / 1.017917 | 98/0/2 .980 | .7714 | IMPROVE |
| BEST=r3 | 30a853718441 | 5000 bnd | - | +88.739 | +128.290 | .531382 | 1.419251 | .896860 | same as r3 | .980 | .7714 | accepted |

bnd = boundary sidecar `optimizer_steps=5000`; historical V2b total 15,000.
r1 vs full4 and r2 vs full4 not measured: UNKNOWN.
V2b vs full4 +71.6 is the prior 300-game pilot (not this session).
Elo vs BEST for r3 uses BEST=v4w_r2; inference rows use 300 games,
150 openings x both colours, 400 reads, search flags OFF.

## C. Commits and tests

Commits this session:
- `56c8b2b` v4w r2: KL policy anchor, multi-target oracle policy, is more policy weight
- `69b2b54` v4w r2: fix KL row_mask device, deterministic KL drift test
Test run (pasted):
```
tests/test_v4w_kl.py ........                                            [ 69%]
tests/test_oracle_mix.py ....                                            [100%]
============================== 13 passed in 5.83s ==============================
```
Baseline test (`tests/test_v4w_loop_baseline.py`, fake IMPROVE):
baseline dir keyed by new BEST sha, copied value CE 0.123, `baseline_v2b`
absent; final run 1 passed. `v4w_loop.py` and other diagnostics are
gitignored, so that fix is on disk only (test is tracked).

## D. Data facts (measured)

Policy targets (probe, 400 oracle rows, seed 235):
- WON rows with target 200/200; each has exactly 1 target (proof-tree OR node
  stores one winning move).
- LOST rows with target 0/200 (policy mask 0); WON without target 0.
- black-to-move 200/200; white-to-move 200/200; target move mismatches 0.
Watkins train trees, node count = file bytes / 6 (upper bound on unique):
e3Nc6 11,096,031; e3b5 85,945,422; e3c5 228,502,873; e3c6 2,168,151;
e3e6 46,947,827; e3g5 46,908,018; easy12 1,402,817; c3e5 7,789,430.
True transposition-deduped unique positions per tree: UNKNOWN (not computed;
full DFS over 228M nodes not feasible in this window).
FEN replay: 262 sampled book nodes, 223 replay legally and class-flip
223/223; 39 fail replay. Cause: book parent links are not a valid tree
(example e2e3_a7a5.book node 34: parent chain 2 e2e3, 3 a7a5, 33 g2g3,
34 e2e3; node 33 has child=0 but node 34 parent=33; e2e3 illegal on ply 4).
Fix: NOT APPLIED; needs transposition-aware path reconstruction.
LCTB: known position `8/8/8/8/8/4kp2/8/5K2 b - - 0 1` = brute-force Win,
external LCTBv1 = Draw. Prior random check: 1059 agree, 0 contradiction,
3941 unresolved. 5000-position target test: NOT RUN (external binary
disagrees; wrapper parse is correct on all other rows).
4.3 unique/depth CSV: NOT PRODUCED; only total-node bounds above.

## E. King top-1 trend

V2b .6941 -> r1 .5902 -> r2 .5764 -> r3 .5314. Monotonic decline,
-0.1627 total; r3 round drop -0.0450 = WARN, not HARD BREAK once the
baseline was keyed to r2. Policy CE moved the other way (1.4223 -> 1.4339
-> 1.4254 -> 1.4193), so king top-1 and policy CE disagree.

## F. Numeric decisions

- Did round 3 improve? YES. +60.836 Elo vs r2, CI [+4.63,+117.05]; accepted.
- BEST vs V2b: +88.739 Elo, CI [+31.57,+145.91].
- BEST vs full4: +128.290 Elo, CI [+69.14,+187.44].
- Value CE gain: V2b .899203 -> r3 .896860 (-0.002343);
  r2 .906228 -> r3 .896860 (-0.009368).
- Cost per round: ~45 min train (6 x 5,000 steps, 17.7-19.8 steps/s)
  + ~7.5 min 300-game arena + ~7 min cheap checks ~= 60 min GPU.
- Disk at finish: 92G free (/mnt/c). GPU: RTX 2070 8 GB, free after runs.
- Bug cost: false BREAK + state reset ~1h40m; WSL reboot ~3h24m wall.

## G. Next steps (proposal only, no training started)

1. More rounds with the same recipe (2-3 rounds, ~1 h each). Evidence:
   r3 still improving and significant vs both references. Approval needed.
2. If king top-1 keeps falling, raise KL weight 0.3 -> 0.5 or freeze policy
   during oracle updates; cost ~1 round to test. Approval needed.
3. Books (V5) only after 4.1 passes: blocked, book parent links invalid.
   Endgames only after 4.2 passes: blocked, external LCTB disagreement.

## H. UNKNOWN

- V2b/r1/r2 vs full4 direct Elo.
- True unique-position counts and depth histograms per Watkins tree.
- Whether LCTB disagreement is a data bug or our query convention.
- Exact round-2 clip fraction (log range only).
- Whether the silent loop death at 20:29 was OS or harness related.
