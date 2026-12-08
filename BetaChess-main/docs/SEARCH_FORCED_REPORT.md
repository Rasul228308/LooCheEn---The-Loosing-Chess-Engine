# SEARCH_FORCED AND VALUE-READINESS REPORT

Date: 2026-12-09. Status: S0-S8 PASS, S9 docs, S10 CONDITIONAL.
All numbers below come from files in `diagnostics/logs/`.

## Audit findings

- `forced_chain` and `mcts_solver` are independent `SearchParams` flags, both default false; `max_forced_chain` defaults 64.
- S2 added `SearchNode.proven: Option<f32>` (side-to-move view), five counters, forced-root shortcut accounting, and bottom-up proof propagation.
- Testable logic is in pure helpers: `forced_chain_can_step` (`native_core/src/search.rs:728`), `proven_from_children` (:811), `recompute_proven` (:838), `choose_visited_slot` (:900), `best_visited_move` (:936).
- `best_visited_move` with `mcts_solver` ON prefers a child proven loss (root win) and avoids a proven-win child when an alternative exists; OFF is bit-identical to the old visit-only choice.
- Bugs found and fixed: Fairy-Stockfish binary was not executable (P7 restart); S6 summed per-game chain maxima (true max UNKNOWN, cap 64); calibration T was divided by `exp(log_t)` (fixed); `_make_infer` local `params` shadowed search params (fixed).
- `cargo test`: 48 passed (`diagnostics/logs/s6_cargo_test.log`), 10 new Rust tests.

## S3 exact equivalence, flags OFF

- OLD worktree `/tmp/bc_old` at `$OLD=c15e026`, separate `CARGO_TARGET_DIR=/tmp/bc_old_target` and `/tmp/bc_old_site`.
- OLD vs OLD: 20/20 identical moves, max visit difference 0.000000 (`diagnostics/logs/search_equiv_old_vs_old.txt`).
- NEW flags OFF vs OLD: 20/20 identical moves, max visit difference 0.000000 (`diagnostics/logs/search_equiv_old_vs_new_off.txt`).
- Information only, both flags ON vs OFF: moves 20/20 same, max visit difference 796 (`search_equiv_off_vs_both.txt`).
- Checkpoint sha256 `f0f958a1...502721` verified in `diagnostics/search_equiv.py`.

## S4 independent oracle

| id | status | n | mismatches |
|---|---|---|---|
| C1 terminal values | PASS | 300 | 0 (`oracle_c1.txt`) |
| C2 forced chains | PASS | 1000 | 0 (`oracle_c2.txt`) |
| C3 no contradictions | PASS | 200 | 0 (`oracle_c3.txt`) |
| C4a under-keying | PASS | 100000 | 0 (`oracle_c4.txt`) |
| C4b over-keying | PASS | 100000 | 0 groups (`oracle_c4.txt`) |

- C1 no-pieces and no-legal-moves-with-pieces both WIN for side to move; explicit FEN `4kb2/4p2p/6r1/8/2n5/8/8/8 w - - 0 43` = 1.0.
- C3: python win/loss 25/25, rust win/loss 32/29, contradictions 0, 901.8 s.
- C4: 84,032 unique keys = 84,032 unique tensors; current key and tensor-hash key have identical equivalence classes; fresh-root 400-read hit rate 0 (`oracle_cache_key.json`).

## S5 plumbing

- PyO3 getters and counters exposed; defaults printed `forced_chain=False mcts_solver=False max_forced_chain=64` (`s5_module.txt`).
- Module `/home/youpiter/work/venv/lib/python3.14/site-packages/betachess_native/__init__.py`, mtime 1796737883.7087362.
- Arena CLI supports per-engine `--forced-chain NAME`, `--mcts-solver NAME`; play.py supports both.
- Smoke 400 reads: OFF 41 moves, counters 0, 748 inferences; ON 41 moves, 7,363 forced steps, 3 proven wins, 2 proven losses, 734 inferences; no illegal move (`s5_smoke.txt`).

## S6 measurement (both flags ON, 150 openings, seed 235, both colours)

| metric | 400 reads | 1600 reads |
|---|---|---|
| games / moves | 300 / 15,573 | 300 / 13,604 |
| one-legal root share | 0.369165 | 0.329241 |
| NN evals total | 251,224 | 3,729,669 |
| NN evals at one-move roots | 45,783 (0.182240) | 635,685 (0.170440) |
| forced-chain mean | 0.472163 | 0.397898 |
| chains ending terminal | 0.058097 | 0.082161 |
| cache hit rate | 0.0 | 0.032705 |
| reads on reused tree | 0.0 | 0.0 |
| proven wins / losses per game | 6.703333 / 1.916667 | 23.336667 / 12.2 |
| seconds per move | 0.153203 | 0.231396 |

- Pool sample (all 3,866,847 rows; fewer than the requested 4M exist): one-legal rows 0.306783; value-loss weight on them 0.310894; ply <=10 repeated >=10 share 0.825643, >=100 0.637120 (`search_pool_stats.json`).

## S7 arena (300 games per pairing, full4 both sides, only flags differ)

| pairing | W/D/L | score | Elo [95% CI] | SPRT | file |
|---|---|---|---|---|---|
| P1 forced_chain 400 | 137/25/138 | 0.498333 | -1.2 [-56.5,54.2] | -0.103 | `search_forced_p1_fc_400.json` |
| P2 mcts_solver 400 | 137/25/138 | 0.498333 | -1.2 [-56.5,54.2] | -0.103 | `search_forced_p2_solver_400.json` |
| P3 both 400 | 137/25/138 | 0.498333 | -1.2 [-56.5,54.2] | -0.103 | `search_forced_p3_both_400.json` |
| P4 both 1600 | 140/14/146 | 0.490000 | -6.9 [-62.3,48.4] | -0.218 | `search_forced_p4_both_1600.json` |
| P5 both 500 vs OFF 400 | 146/34/120 | 0.543333 | +30.2 [-25.4,85.8] | +0.519 | `search_forced_p5_timematch.json` |
| P6 both 400 vs random | 98/0/2 | 0.980000 | n/a | n/a | `search_forced_p6_random.json` |
| P7 n100 / n1000 | 248/3/49; 81/9/210 | 0.831667; 0.285000 | old: 0.8467; 0.2683 | n/a | `search_forced_p7_fairy.json` |

- P1-P3 produced identical games: the flags changed no selected move on these seeded openings, while counters confirm both were active (forced steps/game 3,976.18; proven wins/game 4.4633).
- Stop rule never triggered (P1 and P3 >= 0.40). P5 time matched chose 500 reads; candidate 0.10994 s/move vs baseline 0.10924.
- P6 two non-wins are listed in `search_forced_p6_nonwins.pgn`.

## S8 value-head readiness

- V1 (`s8_v1_value_calibration.json`): held-out CE uncalibrated 0.904403, constant 0.834940, sign 0.6360, ECE 0.0992; bias-only 0.759052, temperature-only 0.750679, T+b 0.726070 (ECE 0.0210).
- V1 bucket CE (uncalibrated / constant): 1-10 0.962026 / 0.793008; 11-30 0.911780 / 0.794362; 31-60 0.858591 / 0.834330; 61+ 0.926340 / 1.174856. The head is worse than a per-phase constant in plies 1-60.
- V2 calibrated arena (`s8_v2_calibrated_arena.json`): 139/25/136, score 0.5050, +3.5 Elo [-51.9,58.8], LLR -0.010 inconclusive.
- V3 value ablation, both flags ON (`s8_v3_value_ablation.json`): q=0 17/40/243, score 0.123333, -340.7 Elo [-424.4,-257.0]. The value head still matters by far more than 100 Elo.
- V4 (`s8_oracle_inventory.json`): 3,363 rows and distinct positions, 0 transpositions, 2,305 exact WDL, max depth 63, 85 boards in human ply<=8 openings, proposed line holdout 316 rows (`f3d5_new`); local LCTB 2-3 piece data 3.57 MB.
- V5 (`s8_v5_bot_feasibility.json`): self-play 452.7 games/h/worker, 1,810.7 with 4 workers, 23,951-95,804 raw labels/h; full4-vs-FSF 3,850.95 games/h, 169,538 labels/h; FSF fixed depth 202.96 pos/s (depth 8), 35.36 (10), 9.58 (12).

## Defaults proposal (not applied)

- Keep all new search flags default OFF.
- Propose `tools/play.py --reads 1600` with flags OFF: at 1600 the flags scored 0.4900 (CI crosses 0) and P7 n100 fell 0.0150, so "not worse" is not established.
- No default, pointer, model_data, or training change was made.

## UNKNOWN

- Exact maximum forced-chain length in S6 (aggregation bug; only cap 64 known).
- Statistical non-inferiority of the new search at equal time: P5 +30.2 Elo, CI includes 0.
- Calibration gain in real games: V2 +3.5 Elo is not significant.
- Unique-position label yield after dedup for bot routes; V5 reports raw rows.
- Whether a 4-6 piece Losing-chess tablebase is buildable in the available disk/time; only estimates exist.
- Human-opening holdout generality: the proposed oracle holdout has one line.
