# SKILL_STATE — SEARCH_FIX_AND_VALUE_READINESS

# Format: `S<n> | status (TODO/RUNNING/PASS/FAIL) | commit sha | evidence file`
# Updated at every state transition. On session death, resume at first non-PASS state.

S0 | PASS | 9b166da | docs/logs/s0_cargo_check.log
S1 | PASS | 9b166da | diagnostics/logs/s2_verify.log ; cargo test 38 passed
S2 | PASS | 1a18330 | docs/SKILL_STATE.md ; ALL F-2..F-5 PASS
S3 | RUNNING | - | -
S4 | TODO | - | -
S5 | TODO | - | -
S6 | TODO | - | -
S7 | TODO | - | -
S8 | TODO | - | -
S9 | TODO | - | -
S10 | TODO | - | -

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

S3: real equivalence test with old build via git worktree / separate target dir; planned after S2 passes.
S4: correctness against independent oracle (python-chess antichess); planned after S3.
S5: plumbing through PyO3 binding + CLI flags; planned after S4.
S6: measurement (150 openings, seed 235, reads 400 and 1600; net full4); planned after S5.
S7: arena (nohup, sequential pairings); planned after S6.
S8: value-head readiness evidence (calibration refit, calibrated arena, ablation, oracle inventory, bot-game feasibility); planned after S7.
S9: docs and defaults (SEARCH_FORCED_REPORT.md <=100 lines; AGENT_STATE.md + NUMERICAL_DECISIONS.md flags "proposed" default OFF); planned after S8.
S10: decision (mandatory final answer in chat and report); run after S9 completes.

S3 | TODO | - | -
S4 | TODO | - | -
S5 | TODO | - | -
S6 | TODO | - | -
S7 | TODO | - | -
S8 | TODO | - | -
S9 | TODO | - | -
S10 | TODO | - | -

## S0 baseline snapshot (read-only)
- git root: /home/youpiter/work/betachess ; source: BetaChess-main/
- HEAD: c15e026c3739fce1ca37209de3a8a6f1a2c70aba (main)
- git status --short: clean (no uncommitted edits, no untracked files)
- git stash list: empty
- $OLD (last commit before first search.rs edit of SEARCH_FORCED work): c15e026c3739fce1ca37209de3a8a6f1a2c70aba (HEAD — tree clean, no uncommitted SEARCH_FORCED WIP)
- /tmp/search_wip.patch: created, empty (0 bytes — no uncommitted search.rs edits to back up)
- cargo check: compiles (0 errors)
- cargo test: 38 passed, 0 failed