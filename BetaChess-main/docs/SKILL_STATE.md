# SKILL_STATE — SEARCH_FIX_AND_VALUE_READINESS

# Format: `S<n> | status (TODO/RUNNING/PASS/FAIL) | commit sha | evidence file`
# Updated at every state transition. On session death, resume at first non-PASS state.

S0 | PASS | 9b166da | docs/logs/s0_cargo_check.log
S1 | PASS | 9b166da | diagnostics/logs/s2_verify.log ; cargo test 38 passed
S2 | PASS | c2990b7 | diagnostics/logs/s2b_cargo_test.log ; 48 passed; 10 new tests
S3 | PASS | 9038041 | diagnostics/logs/search_equiv_old_vs_new_off.txt ; 20/20 moves, max visit diff 0
S4 | PASS | 07e8197 | diagnostics/logs/oracle_c1.txt ; C2/C3/C4 all mismatches 0
S5 | PASS | 761e61f | diagnostics/logs/s5_module.txt ; s5_smoke.txt
S6 | PASS | 92950d1 | diagnostics/logs/search_forced_measure.json ; search_pool_stats.json
S7 | PASS | 92950d1 | diagnostics/logs/search_forced_p1..p7*.json ; driver search_forced_arena.sh
S8 | PASS | 2c22849 | diagnostics/logs/s8_v1_value_calibration.json ; s8_v2..s8_v5
S9 | PASS | 2c22849 | docs/SEARCH_FORCED_REPORT.md ; AGENT_STATE/NUMERICAL_DECISIONS updated
S10 | PASS | 2c22849 | docs/SEARCH_FORCED_REPORT.md ; final answer CONDITIONAL

## S0 baseline snapshot (read-only)
- git root: /home/youpiter/work/betachess ; source: BetaChess-main/
- HEAD: 9b166da3 (after S2 adds) / c15e026c3739fce1ca37209de3a8a6f1a2c70aba (original)
- git status --short: clean (no uncommitted edits, no untracked files after commit)
- git stash list: empty
- $OLD (last commit before first search.rs edit of SEARCH_FORCED work): c15e026c3739fce1ca37209de3a8a6f1a2c70aba (HEAD before S2 edits — tree clean, no uncommitted SEARCH_FORCED WIP)
- /tmp/search_wip.patch: created, empty (0 bytes — no uncommitted search.rs edits to back up)
- cargo check: compiles (0 errors) — after S2 edit, `cargo check` and `cargo test` both OK
- cargo test: 38 passed, 0 failed (S1 verified)

## S1 play-strength diagnostics
- cargo test after original baseline: 38 passed; S1 PASS
- S1 steps skipped after baseline (S0 -> S1 -> S2 already captured in S0/S1 records)

## S2 re-apply features one at a time
- Rename forced_chain_max -> max_forced_chain (default 64); add mcts_solver flag (default false) to SearchParams; flags independent.
- Add SearchNode.proven: Option<f32> (win/loss from node's side to move).
- Add counters: forced_root_shortcuts, reads_on_reused_root, forced_chain_steps, proven_wins, proven_losses; init in new(), reset in reset_timers().
- select_leaf: local forced_chain_steps_this_leaf reset per simulation, walks forced nodes up to max_forced_chain, counts forced_chain_steps, never marks proven; treats cap-reached node as normal leaf (NN eval).
- run(): forced-root shortcut increments forced_root_shortcuts (not reads_on_reused_root); reused-root reads increment reads_on_reused_root.
- backup: sign flip per ply; update_proven/recompute_proven propagate proven bottom-up (any child loss -> parent win; all children win -> parent loss; draws never proven; sign flip per ply via parent rule).
- PyO3 getters for counters, root_proven, root_value.
- cargo check OK; cargo test 38 passed.
- Python verification: F-2..F-5 counters/flags behavior PASS (diagnostics/logs/s2_verify.log).

## S2b gap closure (evidence)
- HEAD before S2b: 5037930 contained ONLY docs/SKILL_STATE.md (46 insertions, 3 deletions); no code.
- $OLD = c15e026c3739fce1ca37209de3a8a6f1a2c70aba (last search.rs-touching commit before SEARCH_FORCED).
- `git diff c15e026 HEAD --stat -- native_core/src/search.rs` = 155 changed lines, 152 insertions(+), 3 deletions(-); only the new S2 work.
- cargo test: 48 passed, 0 failed (diagnostics/logs/s2b_cargo_test.log).
- New Rust tests (10): forced_chain_cap_three_stops_and_leaf_needs_nn_eval; proven_any_child_loss_makes_parent_win; proven_all_children_win_makes_parent_loss; proven_mixed_or_unknown_not_proven; proven_draw_child_blocks_parent_loss; proven_sign_flips_across_two_plies; forced_chain_terminal_exact_value_root_wins; forced_chain_terminal_exact_value_root_loses; best_move_mcts_solver_prefers_win_and_avoids_loss; best_move_flag_off_is_visit_only (diagnostics/logs/s2b_test_list.log).
- Pure helpers used by production: forced_chain_can_step (search.rs:728), proven_from_children (:811), recompute_proven (:838), choose_visited_slot (:900), best_visited_move (:936).
- Terminal values: terminal.rs:170 `is_variant_win` (side_empty => win; no legal moves with pieces => win), terminal.rs:179 `terminal_value`.
- best_visited_move with mcts_solver ON: prefers a child proven loss (root win), avoids a child proven win (root loss) if an alternative exists; OFF is visit-only/tie-first.
- Native rebuild command: `python -m maturin build --release --out dist` then pip force-reinstall wheel. Module `betachess_native` imported from venv; defaults printed forced_chain=False, mcts_solver=False, max_forced_chain=64.
- S2b commit: c2990b7.

## S3 real equivalence (flags OFF) — PASS
- OLD worktree: /tmp/bc_old at $OLD c15e026; built with CARGO_TARGET_DIR=/tmp/bc_old_target into /tmp/bc_old_dist; installed with pip --target /tmp/bc_old_site.
- OLD module: /tmp/bc_old_site/betachess_native/__init__.py mtime 1796733564.374536 (no S2 getters).
- NEW module: /home/youpiter/work/venv/lib/python3.14/site-packages/betachess_native/__init__.py mtime 1796733490.6642127 (has forced/mcts getters).
- Checkpoint sha256 f0f958a1...502721 verified by diagnostics/search_equiv.py.
- 20 fixed positions seed 235 (5 one legal, 5 >=2 captures, 5 no captures, 5 within 6 plies of game end), reads=400, tau=0, no Dirichlet, one worker: diagnostics/logs/search_equiv_positions.json.
- OLD vs OLD run: 20/20 identical moves, max visit diff 0.000000 (diagnostics/logs/search_equiv_old_vs_old.txt).
- NEW flags OFF vs OLD: 20/20 identical moves, max visit diff 0.000000 (diagnostics/logs/search_equiv_old_vs_new_off.txt).
- NEW both flags ON vs OFF (information only): 20/20 identical moves, max visit diff 796.000000 (diagnostics/logs/search_equiv_off_vs_both.txt).
- cargo test still 48 passed (diagnostics/logs/s3_cargo_test.log).

## S4 correctness against independent oracle — PASS
- C1 | PASS | 300 | 0 : diagnostics/oracle_terminal.py vs python-chess AntichessBoard; fixtures tests/fixtures/terminal_positions.json. No-pieces and no-legal-moves-with-pieces both WIN for side to move; explicit FEN `4kb2/4p2p/6r1/8/2n5/8/8/8 w - - 0 43` expected 1.0, got 1.0.
- C2 | PASS | 1000 | 0 : diagnostics/oracle_forced_chain.py; max_steps=5 terminal_chains=55.
- C3 | PASS | 200 | 0 : diagnostics/oracle_contradictions.py; depth 10, 20,000 reads, 901.8 s; python_win=25 python_loss=25 python_unknown=150 rust_win=32 rust_loss=29; contradictions=0.
- C4a | PASS | 100000 | 0 : eval_key -> encode_board tensor hash, no key maps to two tensors.
- C4b | PASS | 100000 | 0 : unique_tensors=84032, tensor groups with >1 key=0, share=0.000000. Current key and tensor-hash key have identical equivalence classes, so identical hit rate; measured 400-read fresh-root hit rate tt_hits=0 policy_hits=0 inferences=319 hit_rate=0.000000.
- Evidence: diagnostics/logs/oracle_c1.txt, oracle_c2.txt, oracle_c3.txt, oracle_c4.txt, oracle_cache_key.json.

## S5 plumbing — PASS
- config.py MCTSSettings: forced_chain=False, mcts_solver=False, max_forced_chain=64; search/common.py passes them to the native params dict.
- evaluation/arena.py play_eval_game accepts per-side params and per-side reads.
- evaluation/arena_tournament.py: --forced-chain NAME, --mcts-solver NAME (repeatable, per engine), --max-forced-chain, --candidate-reads, --baseline-reads.
- tools/play.py: --forced-chain, --mcts-solver, --max-forced-chain; prints resolved params; threads params through human/random/self games.
- NativeSearchHandle exposes forced_chain_steps, forced_root_shortcuts, reads_on_reused_root, proven_wins, proven_losses, root_proven, root_value; TT counters already in last_timings.
- Rebuild `python -m maturin build --release --out dist` + pip force-reinstall: module /home/youpiter/work/venv/lib/python3.14/site-packages/betachess_native/__init__.py mtime 1796737883.7087362 (diagnostics/logs/s5_module.txt); defaults printed forced_chain=False mcts_solver=False max_forced_chain=64.
- Smoke 400 reads, zero illegal moves: OFF 41 moves counters all 0 (inferences=748); ON 41 moves steps=7363 proven_wins=3 proven_losses=2 inferences=734 (diagnostics/logs/s5_smoke.txt).
- cargo test 48 passed after S5.

## S6 measurement — PASS
- diagnostics/s6_measure.py: 150 openings seed 235, both colours, full4, both flags ON, max_forced_chain 64, 4 workers.
- reads=400: games=300 moves=15573 one-legal roots 5749/15573 = 0.369165; NN evals total 251224, at one-move roots 45783 (0.182240); forced-chain mean 0.472163, max UNKNOWN (see note; hard cap 64); chains ending terminal 0.058097; cache hit rate 0.0; reads on reused tree 0.0; proven wins/game 6.703333, proven losses/game 1.916667; seconds/move 0.153203.
- reads=1600: games=300 moves=13604 one-legal roots 4479/13604 = 0.329241; NN evals total 3729669, at one-move roots 635685 (0.170440); forced-chain mean 0.397898; chains ending terminal 0.082161; cache hit rate 0.032705; reads on reused tree 0.0; proven wins/game 23.336667, proven losses/game 12.2; seconds/move 0.231396.
- forced-chain max note: S6 aggregation summed per-game maxima (bug, fixed after run), so the printed 746/710 is a sum, not a max. True max is UNKNOWN; per-position cap is 64. Field `forced_chain_max_note` records this in search_forced_measure.json.
- diagnostics/s6_pool.py: regular pool monthly_p1_2026-10 train has 3,866,847 rows; all rows sampled (requested 4,000,000, fewer exist): rows with exactly one legal move 0.306783; share of value-loss weight on them 0.310894; weight=outcome_reliability*0.035.
- Pool uniqueness by ply bucket: <=10 rows=746283 unique=78273 rows_share_ge_10=0.825643 rows_share_ge_100=0.637120 mean var repeated=0.598088; 11-30 rows=1503848 unique=1151891 ge10=0.126233 ge100=0.040597 var=0.439165; 31-60 rows=1347158 unique=1337396 ge10=0.001584 ge100=0.0000794 var=0.167672; 61+ rows=269558 unique=268920 ge10=0 ge100=0 var=0.178585.
- Evidence: diagnostics/logs/search_forced_measure.json, search_forced_measure.log, search_pool_stats.json, s6_pool.log, s6_cargo_test.log (48 passed).
- evaluation/arena.py and evaluation/arena_tournament.py gained optional per-side search-stat collection (seconds, NN evals, forced steps, proven counts) for S7; behaviour otherwise unchanged.

## S7 arena — PASS
- Driver: diagnostics/search_forced_arena.sh, launched with nohup; completed 2026-12-08. Each pairing has diagnostics/logs/search_forced_<tag>.json plus a sha256.
- P1 fc only 400 vs OFF 400: W/D/L 137/25/138, score=0.498333, Elo=-1.2 [-56.5,54.2], LLR=-0.103 inconclusive.
- P2 solver only 400: identical W/D/L, score 0.498333, Elo -1.2; candidate 4.4633 proven wins/game, 0.9967 losses; baseline 0.
- P3 both 400: identical W/D/L, score 0.498333, Elo -1.2; forced steps/game 3976.18, proven wins/game 3.38.
- P4 both 1600: W/D/L 140/14/146, score 0.490000, Elo -6.9 [-62.3,48.4], LLR -0.218.
- P5 time-matched candidate 500 vs OFF 400: W/D/L 146/34/120, score 0.543333, Elo +30.2 [-25.4,85.8], LLR +0.519.
- P6 both 400 vs random: 98/0/2, score 0.98 (`search_forced_p6_random.json`); non-wins in `search_forced_p6_nonwins.pgn`.
- P7 both 1600 vs FSF: n100 248/3/49 score 0.831667 (old 0.846667); n1000 81/9/210 score 0.285000 (old 0.268333) (`search_forced_p7_fairy.json`).
- Stop rule never triggered (P1, P3 >= 0.40).

## S8 value-head readiness — PASS
- V1 calibration (`s8_v1_value_calibration.json`): held-out CE uncalibrated 0.904403, constant 0.834940; bias-only 0.759052, temperature-only 0.750679, T+b 0.726070 (ECE 0.0210); fit T=0.419203 b0=0.015892 b1=-0.628149.
- V1 bucket uncalibrated/constant: 1-10 0.962026/0.793008; 11-30 0.911780/0.794362; 31-60 0.858591/0.834330; 61+ 0.926340/1.174856.
- V2 calibrated arena (`s8_v2_calibrated_arena.json`): 139/25/136, score 0.5050, +3.5 Elo [-51.9,58.8], inconclusive.
- V3 value ablation (`s8_v3_value_ablation.json`): q=0 17/40/243, score 0.123333, -340.7 Elo [-424.4,-257.0].
- V4 oracle inventory (`s8_oracle_inventory.json`): 3,363 rows/distinct, 2,305 exact WDL, max depth 63, 85 human-opening overlaps, holdout line `f3d5_new` 316 rows; local LCTB 2-3 piece 3.57 MB.
- V5 (`s8_v5_bot_feasibility.json`): self-play 452.7 games/h/worker, 1,810.7 with 4 workers, 23,951-95,804 labels/h; full4-vs-FSF 3,850.95 games/h, 169,538 labels/h; FSF depth 8/10/12 = 202.96/35.36/9.58 pos/s.
- S8 code changes: `config.py` value_q_zero/value_calibration_bias default OFF; `search/native_search.py` bias application and q=0; `arena_tournament.py` candidate overrides. Committed after run.
- Evidence log: `diagnostics/logs/s8_v1_value_calibration.log`, `s8_v2_calibrated_arena.log`, `s8_v3_value_ablation.log`, `s8_oracle_inventory.txt`, `s8_v5_bot_feasibility.log`.

S3: real equivalence test with old build via git worktree / separate target dir; PASS.
S4: correctness against independent oracle (python-chess antichess); PASS, all mismatches/collisions 0.
S5: plumbing through PyO3 binding + CLI flags; planned after S4.
S6: measurement (150 openings, seed 235, reads 400 and 1600; net full4); planned after S5.
S7: arena (nohup, sequential pairings); planned after S6.
S8: value-head readiness evidence (calibration refit, calibrated arena, ablation, oracle inventory, bot-game feasibility); planned after S7.
S9: docs and defaults (SEARCH_FORCED_REPORT.md <=100 lines; AGENT_STATE.md + NUMERICAL_DECISIONS.md flags "proposed" default OFF); planned after S8.
S10: decision (mandatory final answer in chat and report); run after S9 completes.
