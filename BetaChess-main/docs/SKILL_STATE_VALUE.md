# SKILL_STATE_VALUE — VALUE_PILOT_SFV

Format: `S<n> | status | commit | evidence file`
Resume at first state not PASS.

S0 | PASS | 27ab4b3 | diagnostics/logs/sfv_s0_preflight.log
S1 | PASS | pending | diagnostics/logs/sfv_s1_flag_effect.txt
S2 | TODO | - | -
S3 | TODO | - | -
S4 | TODO | - | -
S5 | TODO | - | -
S6 | TODO | - | -
S7 | TODO | - | -

## S0 notes (read-only preflight)

- HEAD fa13893; tree clean; /mnt/c 100G free; GPU 8192 MiB, 606 MiB used.
- full4 sha256 `f0f958a1bcd0115ffb352750fd7b6f260c096905e993c06edd1e9e9aea502721` matches prefix f0f958a1 / suffix 502721.
- sidecar `full4_iter1.pth.tar.resume.pt` sha256 `e375d9040281fba8b045333caa5a32600fee66b5aa860ff8a58b3e353ef214be` matches e375d904.
- SFV-1 spec is AGENT_STATE.md lines 803-837 (older 3-arm variant; this skill's S3 spec supersedes it with V0-V3 and flags OFF).

## S1 flag-effect sanity (existing JSON only)

- P1/P2/P3 keyed by (opening, candidate_color): 300/300 common games each; identical PGN 300/300 pairwise.
- Result: flags no-op in the arena at 400 reads (same selected moves and same games).
- Counters active: P1 1,192,853 forced steps over 300 games; P3 1,014 proven wins and 290 proven losses over 300 games; P2 1,339 proven wins, 299 losses.
- Visit vectors differ on every one_legal (forced-chain) position off vs both: max visit diff 782-796; best move unchanged.
- Evidence `diagnostics/logs/sfv_s1_flag_effect.txt`. No arena run.

## S0 implementation inventory (vs SFV-1 / this skill)

- Per-game value weighting: NOT implemented. Shards store only row `value_weights.npy`; JSONL has `game_id` and `game_length_plies` but `build_shards` does not persist either.
- Oracle mix: NOT implemented. `beta_chess/mixed_pool.py` supports top + replay pools only; no source-tagged oracle rows, no cap logic.
- FSF label path: NOT implemented in training. Fairy-Stockfish appears only in `diagnostics/s8_v5.py` and `diagnostics/fairy_ladder.py`.
- Segmented trainer with PAUSE: implemented. `beta_chess/segmented_run.py:20` `supervise_segments`, honours `pause_path`, tested in `tests/test_full5_segments.py`.
- Existing row value weight: `human_shards.py:178` `outcome_reliability * lambda_h`; `lambda_h` default 0.035 (`human_shards.py:113`).
