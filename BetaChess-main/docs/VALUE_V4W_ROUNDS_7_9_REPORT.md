# V4W rounds 7-9 report (2026-12-15)

## A. Rounds 7-9

| round | steps/s | Elo vs BEST [CI] | king | policy CE | human val CE | oracle train/same/f3d5/book | vs random | WARN | decision | BEST | stall | min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 7 | 13.692 | -44.246 [-100.059,+11.566] | 0.5843 | 1.41331 | 0.893995 | 0.5811/0.5588/1.0091/1.0099 | 98/1/1 | none | STALL | r5 | 1 | 60 |
| 8 | 17.163 | -9.267 [-64.653,+46.119] | 0.5528 | 1.41571 | 0.891221 | 0.5788/0.5579/0.9897/0.9906 | 100/0/0 | none | STALL | r5 | 2 | 80+27 |
| 9 | 15.507 | -23.197 [-78.686,+32.292] | 0.6167 | 1.40582 | 0.894713 | 0.5860/0.5587/1.0112/1.0118 | 98/0/2 | none | STALL | r5 | 3 | 85 |

Round 8: probe abort at seg 5 (1.425020 > baseline + 0.01), resumed at
checks without retraining. Round 8 FSF extra: 100W/10D/190L 0.35.
Final FSF rung for BEST r5: 113W/13D/174L 0.3983 Elo -71.64
[-128.18,-15.11].
Idle gap >30 min: 10:56:09Z -> 12:14:30Z (78 min, BREAK_PROBE while fix +
resume approved). Watchdog events: 08:31:14Z first launch killed + exited
(stale restart_count=2 from Dec 14, stale log mtime), fixed `e96a222`;
09:57:52Z round 8 restart 1 due false-positive data-phase check, fixed
`f5ff661`; 11:19:11Z refused restart (stop_reason BREAK_PROBE).

## B. Elo ladder

BEST unchanged = `v4w_r5` sha `48ee23ea...83ff1`: vs r5 = 0 (same model).
No 300-game runs vs V2b/full4 (only when BEST changes). Historical:
r3 +60.8 vs r2; r5 +10.4 [-45.0,+65.8] vs r3; r5 vs V2b/full4 UNKNOWN.

## C. Strength growth

No. Three rounds Elo vs BEST: -44.246, -9.267, -23.197. Sum = -76.71
(independent-round approx CI [-173,+19], includes 0). All STALL; BEST
unchanged. Policy CE and king top-1 drifted slightly, Elo flat/negative.

## D. Oracle diagnosis

1. Old sampler seeded DFS at node-1 children with depth 1 -> labels inverted, WON targets were opponent replies (rounds 1-6).
2. Legacy oracle sets (f3d5 316, book 312) are 100% label -1 (degenerate AUC 0/sign ~0.5); CE ~0.98-1.02.
3. Method-B sets are colour-aligned (won=black to move, lost=white): AUC ~1 is turn detection, CE ~0.56-0.66.
4. Oracle CE does not track Elo (r1 best legacy CE; r3 +60.8 worst).
5. D2 gradient cosine +0.189 (no conflict), oracle value grad norm 11.0x human, 55% of value gradient at 10% rows.
6. D3 oracle contributes 24.4% of loss share (value 0.0639, KL 0.0213, policy 0.0745).
7. D4 r3-r6 pools tiny: unique 2,142-21,622, mean repeats 36-373, mostly e3b5/e3Nc6, ply 11-20; batches chunk-pure (share 0.090, min 0/max 1).
8. D5 n=5 Elo-known correlations meaningless (turn proxy); causal effect UNKNOWN (no control round).
9. D6 held-out is one tree only (f3d5_new.proof); per-tree generalisation UNKNOWN.
10. D8 forced-root fast path saves ~3,765 reads/game; 36.7% of arena plies have 1 legal move.

## E. Fix list

- F1-F4 stop gates, probe delta env, grad-skip WARN, crash vs stop: `c390065`, probe wiring `f5ff661`; tests pass.
- F5 phase fields, F6 forced-root arena + 600 games: `c390065`; tests pass.
- F7 decision rules/cap/no-control: `c390065`; F8 baseline cache, F9 --start-round: tests in `c390065`.
- F10 bg_guard: `c390065` + stale-health fix here; guarded run rc=0.
- F11 watchdog: `c390065`, stale-state + startup grace `e96a222`, data-flat + arena CI `f5ff661`.
- F12 code map: `c390065`, updated `78de428`.
- S4/S5: `78de428`, `f4d5cdb`; S7 diagnostics: `docs/V4W_CPU_DIAGNOSIS.md`.
- Tests: 48 passed (v4w_fixes, watkins_pool, arena_tournament, round4, loop_baseline, kl).

## F. Top 5 review risks

1. `v4w_loop.py:66` KL_WEIGHT + teacher = current BEST, not frozen V2b (recipe drift vs stated recipe).
2. `v4w_loop.py:98` disk_free_gb hard-codes /mnt/c.
3. `v4w_loop.py:581` best_metrics cache/staleness after IMPROVE.
4. `v4w_loop.py:298` ensure_round_data reuses round data; diagnostics scripts are gitignored (not versioned).
5. `tools/v4w_watchdog.py:441` phase checks trust loop_state; startup grace 120s may hide short stalls.

## G. UNKNOWN

- Direct Elo of final BEST r5 vs V2b and full4 (not run, BEST unchanged).
- Causal effect of oracle rows (no control round).
- Exact old 60.66% queen+king tie-free king metric (definition not in code).
- r1/r2 Elo and CE entries missing in legacy state.
- LCTB internal consistency and book 39-node repair classification (not run).
- Production 15,000-read search setting behavior.
