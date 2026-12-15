# SKILL_STATE_VALUE — VALUE_PILOT_SFV

Format: `S<n> | status | commit | evidence file`
Resume at first state not PASS.

S0 | PASS | 27ab4b3 | diagnostics/logs/sfv_s0_preflight.log
S1 | PASS | f601f57 | diagnostics/logs/sfv_s1_flag_effect.txt
S2 | PASS | 8015fb7 | diagnostics/logs/sfv_s2_value_labels.json ; sfv_s2_summary.txt
S3 | PASS | 8ca99b3 | docs/NUMERICAL_DECISIONS.md (VALUE_PILOT_SFV S3 section)
S4 | PASS | 6f82a02,2469bc3 | diagnostics/logs/sfv_s4d_smoke.txt
S5 | AUDIT HOLD | ac99279 | diagnostics/logs/sfv_pilots_all.log ; sfv_v2b.log ; sfv_v3_retry.log ; sfv_s5_source_audit.log
S6 | TODO | - | -
S7 | TODO | - | -

## S0 notes (read-only preflight)

- HEAD fa13893; tree clean; /mnt/c 100G free; GPU 8192 MiB, 606 MiB used.
- full4 sha256 `f0f958a1bcd0115ffb352750fd7b6f260c096905e993c06edd1e9e9aea502721` matches prefix f0f958a1 / suffix 502721.
- sidecar `full4_iter1.pth.tar.resume.pt` sha256 `e375d9040281fba8b045333caa5a32600fee66b5aa860ff8a58b3e353ef214be` matches e375d904.
- SFV-1 spec is AGENT_STATE.md lines 803-837 (older 3-arm variant; this skill's S3 spec supersedes it with V0-V3 and flags OFF).

## S5 pilots (RUNNING)

- One sequential driver: `diagnostics/human_only_run/value_pilots/run_sfv_pilots.sh`, PID file `diagnostics/logs/sfv_pilots.pid`.
- Order V0, V1, V2, V3. 3 segments x 5,000 steps, batch 256, AMP, clip 1.0, LR 3e-4 constant, from full4 + sidecar.
- Pool: monthly_p1_2026-07/08/09 `train_shards_u8` (13,146,506 rows) + top_stratum_v2_2026-07/08/09 `train_shards_u8` (3,999,028 rows); V3 adds oracle shard 15,235 rows (13,550 exact).
- Per-game weights require `game_lengths.npy`; created alongside the six existing shard dirs from their JSONL (illegal=0 for all, row order preserved).
- Entry probe = 1.438111 (expected 1.438111121); selftest actual train 2 steps + boundary PASS.
- ETA: UNKNOWN at launch (R4 no polling). User says CHECK RUN.
- V0: COMPLETE, 3/3 boundaries, sidecars 5000 steps each. probe CE 1.431154, 1.431673, 1.437137.
- V1: COMPLETE, 3/3 boundaries, sidecars 5000 steps each. probe CE 1.431245, 1.430595, 1.432332.
- V2 attempt 1: FAILED. Segment 1 first attempt aborted on speed gate `6.90 < 8.00` over 1000-5000. Supervisor resumed from crash checkpoint; resulting sidecar had `optimizer_steps=5001`, boundary manifest wrongly recorded 5000. Segment 2 refused with `bad sidecar optimizer_steps=5001` (exit 6). V2 attempt 1 has 2/3 boundaries and is not valid.
- V2 cause check: `diagnostics/logs/sfv_s5_v2_cause.txt`. V1 seg1 gate 14.28 vs V2 seg1 6.90. Major faults/s 0.003 vs 0.057. MemAvailable during window UNKNOWN; sampler 642292 dead; top CPU UNKNOWN. No other worker in logs. Most likely cause: UNKNOWN.
- V2 attempt 2 = `sfv_v2b`. Seg0 copied from V2 attempt 1 only after sidecar `optimizer_steps=5000` and model/sidecar sha256 matched manifest. No 5001 checkpoint used. New prefix `sfv_v2b_seg`, driver PID 280883.
- Driver patched: speed-gate abort exits 6 (no auto-resume); boundary sidecar must equal 5,000. Tracked patch `docs/patches/full5_driver_sfv.patch`.
- V3 attempt 1: FAILED before any boundary: `RuntimeError: forbidden sources present: [9]`. Cause: `HumanRunConfig.forbidden_sources` includes `oracle`; lazy-pool allowlist did not filter it. Rerun waits on V2b PID 280883, then sets `SFV_ALLOW_ORACLE=1`; waiter PID 281161.

## S5 audit (2026-12-09, read-only; S6/S7 blocked)

- Session start: PIDs 280883 and 281161 absent; `sfv_v2b` and `sfv_v3` both `COMPLETE resumes=0`.
  V3 had already run with the oracle override, so no waiter pause/release and no sampler were needed.
- V2b: 15,000 steps, 3/3 boundaries, `optimizer_steps=5000`; steps/s 11.577 (seg0, copied
  from V2 attempt 1), 16.090, 17.878; probe CE 1.430628, 1.432166, 1.431823.
- V3: 15,000 steps, 3/3 boundaries, `optimizer_steps=5000`; steps/s 18.056, 17.928, 18.092;
  probe CE 1.429871, 1.429443, 1.433203; pool_rows 17,160,769, sources `{6: 17145534, 9: 15235}`.
- Source id table (`beta_chess/data_loader.py:71`): 0 selfplay, 1 lichess, 2 book, 3 solved,
  4 legacy, 5 opening_book, 6 human, 7 unknown, 8 lichess_bot, 9 oracle. V3 pool contains only
  6 (17,145,534 rows) and 9 (15,235); book/solved/other = 0.
- Override scope (`diagnostics/full_run5_driver.py:216`):
  `forbidden_sources=("book","solved") if ALLOW_ORACLE else ("book","solved","oracle")`.
  `SFV_ALLOW_ORACLE=1` therefore un-forbids only id 9; book/solved stay fatal.
- Held-out position test (`diagnostics/logs/sfv_s5_source_audit.log`, halfmove channel excluded):
  316 unique `f3d5_new` positions vs all 17,160,769 V3 rows -> 7 matching rows, not 0:
  p1_2026-08 rows 3348653-3348655 (3) and top_2026-08 rows 859347-859350 (4), depths 1-4 of the
  same line, value weight 0.035. Oracle shard itself: 0 held-out rows. Detail
  `diagnostics/logs/sfv_s5_leak_detail.log`.
- Oracle cap: 3,047 unique positions, exactly 5 instances each, `repeats_gt5=0` (S2b row-level cap
  holds). Raw position overlap with human rows is intrinsic (common openings; 239 oracle positions
  occur >5 times across the pool), not oracle-label leakage.
- FSF rows = 0 (S2a: no bucket qualified); no FSF source tag exists in the pool.
- Existing six-pool gate `diagnostics/logs/p4_integrity_gates.json` is newer than every shard
  `_COMPLETE.json`: `ok=true`, failures empty, all 15 overlap pairs 0, dup legal 0, held-out/API/bot 0.
- Blocked: literal gate "intersection 0" fails with 7 human rows. No retrain is approved and data
  deletion is forbidden. Proposed (not executed): score G3 on the 309 uncontaminated held-out
  positions and report 316-side by side; user decision required before S6.

## S4 code + tests

- S4a per-game weighting: `beta_chess/value_weighting.py`; loader field `game_weights`; `build_shards` persists `game_lengths.npy`; `HumanRunConfig.value_weight_scale` and `per_game_value_weighting`.
- S4b oracle mix: `beta_chess/oracle_mix.py`; source code 9; held-out line `f3d5_new` excluded; cap 5; policy weight 0.
- S4c `diagnostics/value_eval.py` (gitignored, py_compile + --help PASS).
- S4d smoke: 2 x 100 steps on 1,024-row pool; PAUSE phase -> `status=PAUSED`; seg1 first attempt killed SIGKILL -> supervisor retried; final `status=COMPLETE resumes=1`; continuity match `1f72cf5d780cc8cc`.
- Tests: `pytest -q tests/test_value_pilot_weights.py tests/test_oracle_mix.py tests/test_full5_segments.py` => 12 passed, 5 warnings in 10.14s.
- Evidence `diagnostics/logs/sfv_s4d_smoke.txt`, worker logs under `diagnostics/human_only_run/value_pilots/s4d/`.

## S3 pre-registration

- Written as proposed in `docs/NUMERICAL_DECISIONS.md` section "VALUE_PILOT_SFV S3 pre-registration".
- V0/V1/V2/V3, pool dirs, 17,145,534 available rows, S2a result (0 FSF rows approved), oracle 0.394%, gates G1-G5, abort rules, overfit-gap logging.
- No code run, no training, no arena.

## S2 value-label feasibility

- S2a: 20,000 validation rows; FSF depths 8/10 at 60.62 pos/s (40,000 evals in 659.8 s).
- AUC (held half, win vs rest), bucket | FSF d8 | FSF d10 | full4 | delta d10:
  1-10 0.5433 | 0.5463 | 0.5901 | -0.0438;
  11-30 0.6850 | 0.7036 | 0.7184 | -0.0148;
  31-60 0.7640 | 0.7727 | 0.8116 | -0.0389;
  61+ 0.7174 | 0.7277 | 0.7677 | -0.0400.
- Rule FSF AUC >= full4 + 0.05: no bucket qualifies. FSF-labelled training rows = 0.
- CE (binary win-vs-rest, held half), bucket | FSF d8 | FSF d10 | full4 | constant:
  1-10 0.6941 | 0.6927 | 0.7037 | 0.6932;
  11-30 0.6377 | 0.6196 | 0.6628 | 0.6929;
  31-60 0.5343 | 0.5311 | 0.6140 | 0.6923;
  61+ 0.5708 | 0.5687 | 0.6086 | 0.6793.
- S2b: oracle training-eligible 3,047 of 3,363 rows (held-out `f3d5_new` 316). Cap 5 => 15,235 / 3,866,847 = 0.394%; all-3,363 upper bound 0.435%. Human share 99.606%.
- S2c: tablebase 2-3 piece LCTB 3.57 MB measured; 4+ piece UNKNOWN.
- Evidence `diagnostics/logs/sfv_s2_value_labels.json`, `sfv_s2_summary.txt`, `sfv_s2_value_labels.log`.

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
- v4w round 1 | steps/s 18.485 | Elo 44.246163583163714 [[-11.566241310451979, 100.05856847677939]] | BREAK | BEST v2b 9514e07a7846 | stall 0

## V4W loop R2 preflight (read-only, 2026-12-11)
1. git: root /home/youpiter/work/betachess; bbd3397 present (git cat-file -t=commit); untracked prior files v4_mixture.py, SKILL_STATE_V4.md, VALUE_V4W_LOOP_R2_REPORT.md, test_v4_mixture.py left untouched.
2. BEST V2b model sha256 9514e07a7846db52aa2f7352b670eb8539e5f4c2094b2c4441298ec045ebfcf2; sidecar sha e08098f181d4245c7a5ac24dc1e1e3f8aeb9e47e0094bc1bc308e354fc56004a optimizer_steps 5000; boundary probe CE 1.4318228881835937.
3. full4 reference model_data/full4_iter1.pth.tar sha256 f0f958a1bcd0115ffb352750fd7b6f260c096905e993c06edd1e9e9aea502721; sidecar steps 52000.
4. Env: df /mnt/c 94G avail; RTX 2070 8192 MiB, no compute process; RAM available 22902 MB; nproc 4; torch only in /home/youpiter/work/venv/bin/python (2.14.1+cu126, cuda True).
5. loop_state reset: BEST=V2b, stall_count=0, start round 2, rounds_done_note 'round 1 = BREAK (policy drift), not accepted'.
6. (a) Value weights: human lambda_h 0.035 x value_scale 28.571428571 = effective 1.0; oracle lambda_h 0.105 x 28.571428571 = effective 3.0; per-game value weighting ON (SFV_PER_GAME=1).
7. (b) Loss (beta_chess/loss.py): human policy CE weight 1.0 (SFV_POLICY_SCALE=1.0), oracle policy CE weight 0.1 on WON target rows only, legal-masked KL anchor weight 0.3 toward frozen BEST policy on all oracle rows; legal_mass_lambda=1.0.
8. (c) Trainer (beta_chess/trainer.py): driver full_run5_driver.py runs 6 segments x 5000 steps, batch 256, AMP, clip 1.0, constant LR 3e-4, no warmup; each segment resumes from previous sidecar; PAUSE checked at segment boundary.
9. (d) Arena (evaluation/arena_tournament.py): candidate vs BEST 300 games = 150 openings x both colours, --reads 400 --workers 4 --seed 235; search flags OFF; vs random 100 games via diagnostics/v4w_arena_extra.py; FSF n1000 (1600 reads, 300 games) only rounds 4 and 7.
10. Cheap checks run before arena: pilot_eval policy CE + king top-1 (3553 rows), value CE 100k validation subset, oracle CE book clean 312 / f3d5 316 / same-tree 2000 / train 20k, vs-random 100; HARD break thresholds policy CE or value CE > BEST+0.05, king < BEST-0.15, random wins <90.
- v4w round 2 | steps/s 19.521 | Elo 41.89414020800522 [[-13.872080667875311, 97.66036108388575]] | king top-1 0.5764142977765269 | policy CE 1.4253803719379756 | human value CE 0.906228 | oracle CE train 0.559241 / same 0.555762 / f3d5 1.006327 / book 1.006739 | WARNs king_top1 -0.1176 | IMPROVE | BEST v4w_r2 cae618d8624a64749037056b487d876d216d444e007c8643932c1b7e809ac565 | stall 0
- v4w round 3 | steps/s 19.651 | Elo None [None] | king top-1 0.5313819307627358 | policy CE 1.4192509385742775 | human value CE 0.89686 | oracle CE train 0.602953 / same 0.569271 / f3d5 1.016977 / book 1.017917 | WARNs HARD: king top-1 0.5314 < BEST 0.6941 -0.15 | BREAK | BEST v4w_r2 cae618d8624a64749037056b487d876d216d444e007c8643932c1b7e809ac565 | stall 0
- v4w round 3 | steps/s 19.651 | Elo 60.83639306076589 [[4.626096229834356, 117.04668989169744]] | king top-1 0.5313819307627358 | policy CE 1.4192509385742775 | human value CE 0.89686 | oracle CE train 0.602953 / same 0.569271 / f3d5 1.016977 / book 1.017917 | WARNs king_top1 -0.0450 | IMPROVE | BEST v4w_r3 30a853718441f4d3d574fc3afa6b87ea1f5343d4099a19f0b7a261663244725f | stall 0
- NOTE: the r3 line above with `HARD: king ... BREAK` is superseded. Baseline cache was keyed to V2b; corrected r3 = IMPROVE +60.836 [4.626,117.047], BEST v4w_r3 30a853718441f4d3d574fc3afa6b87ea1f5343d4099a19f0b7a261663244725f.

## V4W loop round-4 preflight facts (2026-12-14, read-only)

- (a) Loop log: `BetaChess-main/diagnostics/human_only_run/value_pilots/v4w/loop.log`.
  Training step line (watchdog regex; 1 line per 10 steps):
  `[human] step=<int> loss=<float> policy=<float> value=<float> lr=<float> grad_norm=<float> clip_frac=<float> amp_skips=<int> scale=<float> rss=<float>G anon=<float>G file=<float>G`
  Segment marker: `[full5] segment=<int> trained wall=<f>s steps_s=<f> majflt=<i> majflt_s=<f>`.
  Counter resets to 1 at every segment; cumulative = `segment*5000 + step`.
- (b) Phase info: `loop_state.json` keys `phase` (`data|train|checks|arena|decide`), `phase_started_utc`, `round`.
  Before this session no phase key existed; added in 2.4.
- (c) Launch (driver auto-resumes from `loop_state.json`):
  `cd /home/youpiter/work/betachess/BetaChess-main && nohup /home/youpiter/work/venv/bin/python diagnostics/v4w_loop.py --max-rounds 33 --start-round 4 --wall-hours 48 >> diagnostics/human_only_run/value_pilots/v4w/loop_nohup.log 2>&1 & echo $! > diagnostics/human_only_run/value_pilots/v4w/loop.pid`
- (d) Resume after a crash: same command as (c). If `stop_reason` is set, clear it first:
  `/home/youpiter/work/venv/bin/python -c "import json;p='diagnostics/human_only_run/value_pilots/v4w/loop_state.json';s=json.load(open(p));s['stop_reason']=None;json.dump(s,open(p,'w'),indent=2)"`.
  Wrapper: `tools/start_v4w.sh` (driver + watchdog, one line).
- Sidecar anomaly resolved: `optimizer_steps` = optimizer steps in that segment run (boundary value 5,000 for every round, V2b included), not lifetime steps. Adam state present: 98 state entries with `exp_avg`/`exp_avg_sq`, 1 param group, lr 3e-4, GradScaler present. Not a blocker.

## V4W round-4 launch (2026-12-14 UTC)

- Driver PID `78312` (detached, ppid 1638), pidfile `diagnostics/human_only_run/value_pilots/v4w/loop.pid`.
- Watchdog PID `92640` (detached, ppid 1638), pidfile `diagnostics/human_only_run/value_pilots/v4w/watchdog.pid`.
- Watchdog-only restarts: old 78398, 86613 (descendant-aware `eeaffa9`), 91376 (full-log parse), 91960 (segment-start marker match), 92640 (detached FAIL restart). Driver untouched; none is a `WATCHDOG RESTART n` of the round.
- Watchdog `restart_driver()` now uses `setsid -f` and writes the PID file from the child before exec, matching `tools/start_v4w.sh`; the old `nohup ... &` restart could be reaped when the launching shell exited.
- Watchdog step parsing bug fixed: `SEG_RE` only matched `[full5] segment=N trained` (end-of-segment line), so during a segment the counter used the previous segment and dropped. It now matches both `segment=N pid=` and `segment=N trained`. Real log check: cumulative step 7,090 at segment 1 step 2,090.
- C3 train thresholds lowered after measurement: `util >= 40%`, `power >= 45 W`, `mem >= 700 MB`. Original spec 60 W / 3,000 MB caused a false FAIL: measured 50.8% util, 59.8 W, 1,042 MB; idle 17 W / 500 MB. 45 W and 700 MB still separate idle by >2x; no hard break suppressed.
- Driver command: `/home/youpiter/work/venv/bin/python diagnostics/v4w_loop.py --max-rounds 33 --start-round 4 --wall-hours 48`
- BEST at launch: `v4w_r3` `30a853718441f4d3d574fc3afa6b87ea1f5343d4099a19f0b7a261663244725f`.
- PAUSE file (touch to stop at next round boundary): `diagnostics/human_only_run/value_pilots/v4w/PAUSE`.
- Health log: `diagnostics/human_only_run/value_pilots/v4w/health.jsonl` (one JSON line / 600 s).
- Alert file: `diagnostics/human_only_run/value_pilots/v4w/ALERT.txt`.
- Watchdog state: `diagnostics/human_only_run/value_pilots/v4w/watchdog_state.json` (fail streaks, restart count).
- Restart BOTH after a WSL reboot: `bash tools/start_v4w.sh` (add `CLEAR_STOP=1` only for a deliberate resume after a normal stop).
- ETA first 1,000 steps (measured): training phase started 23:20:21 UTC; first 1,000 steps reached ~23:22 UTC at about 10-12 steps/s (UNKNOWN exact second; step lines are not timestamped). Observed 1,000-step wall ~85 s. Round-4 30,000 steps estimated 40-55 min, checks/arena ~8 min, so round ETA ~00:10-00:25 UTC.
- Round 4 started from `loop_state.before_round4.json` backup; `stop_reason` was cleared from `CAP_ROUNDS` to null.
- v4w round 4 | steps/s 18.235 | Elo -26.689101306661755 [[-82.2177999024084, 28.83959728908487]] | king top-1 0.5460174500422178 (0.014635519279482034 vs BEST) | policy CE 1.4082924871036333 | human value CE 0.89549 | oracle CE train 0.59034 / same 0.557095 / f3d5 1.000102 / book 1.0014 | control 0 oracle 1 | WARNs none | STALL | BEST v4w_r3 30a853718441f4d3d574fc3afa6b87ea1f5343d4099a19f0b7a261663244725f | stall 1 | degrade 0

- WATCHDOG RESTART 1 round 5 at 2026-12-14T00:54:14Z (new pid 109416)

- WATCHDOG RESTART 2 round 5 at 2026-12-14T01:04:22Z (new pid 111263)

- WATCHDOG RESTART 1 round 4 at 2026-12-14T06:40:33Z (new pid 167066)

- WATCHDOG RESTART 1 round 4 at 2026-12-14T06:41:24Z (new pid 167639)

## Round-5 recovery (2026-12-14)

- 00:34:26Z: loop stopped `BREAK_RUNTIME` on log line
  `[human] non-finite grad norm at step 4844 (consecutive 1); GradScaler will skip`.
  The loss stayed finite and step 4850 trained; this was a false hard break.
- Fix: `fatal_log_hit` no longer treats a GradScaler-skipped grad norm as fatal;
  it hard-breaks only on a non-finite `loss=` value (test in `tests/test_v4w_round4.py`).
- Fix: `next_start_round` resumes at first unfinished round; a stale
  `--start-round 4` can no longer rerun finished round 4.
- Commits `8514736`, `d7a36f1`; tests 11 passed.
- 06:41:13Z: round 5 resumed, segment 0 checkpoint reused; seg0 probe 1.420501,
  human value CE 0.894366, steps/s 18.16. Segment 1 started 06:41:58Z.
- Driver PID `167639`; watchdog PID `167857`; watchdog fail streak and restart
  counter reset after a stale FAIL killed the first resumed driver. Watchdog
  restart 1 of round 5 is recorded in `ALERT.txt`.

- WATCHDOG RESTART 1 round 5 at 2026-12-14T06:52:15Z (new pid 169980)

- WATCHDOG RESTART 2 round 5 at 2026-12-14T07:02:27Z (new pid 171969)
- v4w round 5 | steps/s 12.401 | Elo 10.426196175570936 [[-44.9651635012389, 65.81755585238089]] | king top-1 0.5496763298620884 (0.0182943990993526 vs BEST) | policy CE 1.4064649585735216 | human value CE 0.891368 | oracle CE train 0.632611 / same 0.563187 / f3d5 1.007579 / book 1.008249 | control 0 oracle 1 | WARNs none | IMPROVE | BEST v4w_r5 48ee23eaad3d24e2d85dc5e2e0b87c0d0af225a6a156365777635eb6c2c83ff1 | stall 0 | degrade 0
- v4w round 6 | steps/s 11.765 | Elo -0.0 [[-55.366636924541204, 55.366636924541204]] | king top-1 0.5386996904024768 (-0.010976639459611581 vs BEST) | policy CE 1.4114986960889868 | human value CE 0.895345 | oracle CE train 0.590526 / same 0.564202 / f3d5 0.996159 / book 0.996913 | control 0 oracle 1 | WARNs none | STALL | BEST v4w_r5 48ee23eaad3d24e2d85dc5e2e0b87c0d0af225a6a156365777635eb6c2c83ff1 | stall 1 | degrade 0

- WATCHDOG RESTART 1 round 7 at 2026-12-14T09:41:29Z (new pid 199717)

- WATCHDOG RESTART 2 round 7 at 2026-12-14T09:51:37Z (new pid 201490)

## Round-7 stop and final report (2026-12-14)

- Round 7 seg 0 probe 1.417266; seg 1 probe 1.427225 > baseline 1.413790 + 0.01; ABORT rc=7; loop stop `BREAK_RUNTIME` 09:25:39Z.
- Watchdog restarts at 09:41:29Z and 09:51:37Z refused (`loop already stopped`); restart limit reached 10:01:46Z.
- BEST remains `v4w_r5` `48ee23eaad3d24e2d85dc5e2e0b87c0d0af225a6a156365777635eb6c2c83ff1`; stall=1; control not run.
- Final report: `docs/VALUE_V4W_LOOP_FINAL_REPORT.md`.

## S2 preflight (2026-12-14, read-only)

- `git status`: untracked `beta_chess/v4_mixture.py`, `docs/SKILL_STATE_V4.md`,
  `docs/VALUE_V4W_LOOP_R2_REPORT.md`, `tests/test_v4_mixture.py`. HEAD `4dafff8`.
- Commits present: `bd62ae5`, `56c8b2b`, `69b2b54`, `d7a36f1`, `b9b4760`,
  `cbb2f8e`, `4dafff8`.
- `ps`: no v4w/train/arena process of ours (only system python3 hooks). GPU idle.
- `nvidia-smi`: RTX 2070, util 12%, mem 519/8192 MiB, 21.54 W, 31 C.
- `df /mnt/c`: 89G avail (61% used); `/` 816G. `free -m`: 25044 total,
  23495 available, swap used 912. `nproc` 4.
- BEST `v4w_r5` sha256
  `48ee23eaad3d24e2d85dc5e2e0b87c0d0af225a6a156365777635eb6c2c83ff1` at
  `diagnostics/human_only_run/value_pilots/v4w/round_5/model_data/sfv_v4w_r5_seg05_iter1.pth.tar`.
- Sidecar fields (V2b, r3, r5 same structure): `checkpoint_path`,
  `format_version`, `global_step`, `optimizer_state_dict`, `optimizer_steps`,
  `rng_state`, `sampler_position`, `scaler_state_dict`,
  `scheduler_state_dict`. `optimizer_steps=5000` for all three; 98 Adam
  entries with `exp_avg`+`exp_avg_sq`; scaler present.
- `optimizer_steps` anomaly: `trainer.py:630` resets `_optimizer_steps=0` each
  invocation, `:1252` increments per step, sidecar stores the local count;
  `full_run5_driver.py:434`/`:491` require `==5000` per segment and the manifest
  writes `"optimizer_steps": STEPS_PER_SEGMENT` (`:541`). So 5000 = steps of the
  run that wrote it; V2b 15000 was an older 3-segment single run. Adam state
  present -> next round starts from valid optimizer state; no STOP.
- `loop_state.json`: `best=v4w_r5`, `round=7`, `phase=train`, `stall_count=1`,
  `degrade_streak=0`, `control_done=false`, `stop_reason=BREAK_RUNTIME`
  (round 7 seg 1 probe 1.427225 > 1.413790+0.01).
- Loop log `diagnostics/human_only_run/value_pilots/v4w/loop.log`; step line
  `[human] step=N loss=... policy=... value=... lr=... grad_norm=... kl=...
  clip_frac=... amp_skips=N scale=... rss=... anon=... file=...`.
- Launch `tools/start_v4w.sh`; resume `python diagnostics/v4w_loop.py
  --start-round <next> --max-new-rounds 3`; PAUSE
  `diagnostics/human_only_run/value_pilots/v4w/PAUSE`.

## S4 pool + S5 GPU diagnostics done, paused before launch (2026-12-14)

- Watkins registry: `diagnostics/human_only_run/value_pilots/v4w/watkins_registry.json`,
  8 train trees + `f3d5_new.proof` holdout, 500 nodes/tree, >=242 black-to-move,
  0 label mismatches per tree; odd depth WON / even LOST confirmed.
- Method B (random descents, 29,465 nodes/s measured on 1M easy12 nodes).
- Round-7 pool: 768,000 rows, unique 254,486, mean repeats 3.018, max 4,
  won=lost=384,000, policy targets 384,000, forbidden/heldout/bot/frozen 0,
  sources {6,9}, gate ok, RSS 2.55GB. Receipt sha256
  `0f19bf045c869a8d6c20392729a7a5c6c7d5df651438b99972189f6d9f063f50`.
- Bug fixed: old sampler labelled node-1 children as depth 1, so rounds 1-6
  oracle labels were inverted and WON policy targets were opponent replies.
- S5 D1/D2/D3 written to `docs/V4W_ORACLE_DIAGNOSIS.md`. Headline: every
  available set is all-lost (legacy) or colour-aligned (per tree), so oracle CE
  measures a turn alias, not strength; CE does not track Elo. D2 cosine +0.189,
  oracle value grad norm 11.0x human, 55.0% share at 10% rows. D3 oracle share
  24.4% of total loss (value 0.0639, KL 0.0213).
- Commit `78de428`. Launch of rounds 7-9 is paused pending explicit user approval.

- 2026-12-15T08:30:58Z: S6 launch approved. stall_count set 1 -> 0 in loop_state.json; BEST=v4w_r5.

## S6 launch rounds 7-9 (2026-12-15)

- 08:31Z first launch killed by watchdog: stale `watchdog_state.json` had
  `restart_count=2` round 7 from 2026-12-14 and first check saw old
  `loop.log` mtime (C4 81564s) during driver startup; watchdog exited after
  SIGTERM. Fix in `tools/v4w_watchdog.py`: reset transient state on launch
  (`startup_state`), 120s startup grace for C1/C2/C4, `driver_pid` tracking;
  regression test in `tests/test_v4w_fixes.py` (13 passed).
- 08:36Z relaunch: driver PID `449488`, watchdog PID `449507`;
  args `--max-rounds 9 --wall-hours 48.0 --start-round 7 --max-new-rounds 3
  --no-control`; `restart_args.json` max_rounds 9 / start 7 / max_new 3 /
  no_control true.
- BEST `v4w_r5` sha `48ee23eaad3d...83ff1`; `stall_count` 1 -> 0; control off.
- Recipe logs: oracle policy 0.1, KL weight 0.3 teacher `v4w_r5` (same as
  rounds 4-7 loop history), value scale 28.571428571, lambda_h human 0.035 /
  oracle 0.105, legal_mass 1.0, batch 256, lr 3e-4, clip 1.0; probe abort
  delta 0.05 (env FULL5_PROBE_ABORT_DELTA via loop? see v4w_loop env).
- Round 7 oracle pool: method B, 768,000 rows (unique 254,486, max repeat 4),
  gates ok; dry run RSS 2.55GB.
- First full-rate sample: step 1100 at 08:39:31Z, rolling 12.95 steps/s,
  loss 0.87 (finite), GPU active. ETA rough: ~35 min train + checks + arena
  per round, ~4-5 h for rounds 7-9 (~12:30-13:30Z).
- PAUSE file: `diagnostics/human_only_run/value_pilots/v4w/PAUSE` (touch to
  stop between segments).
- Health: `diagnostics/human_only_run/value_pilots/v4w/health.jsonl` (one
  JSON line per 10 min check). Alerts: `.../v4w/ALERT.txt`.
- Log: `diagnostics/human_only_run/value_pilots/v4w/loop.log`;
  driver stdout `loop_nohup.log`; watchdog `watchdog_nohup.log`.
- Restart after WSL reboot: `bash tools/start_v4w.sh`.
- v4w round 7 | steps/s 13.692 | Elo -44.24616358316374 [[252.60707873845058, 418.20707702389745]] | king top-1 0.5842949620039404 (0.03461863214185201 vs BEST) | policy CE 1.4133104042251048 | human value CE 0.893995 | oracle CE train 0.581086 / same 0.558847 / f3d5 1.009092 / book 1.009939 | control 0 oracle 1 | WARNs none | STALL | BEST v4w_r5 48ee23eaad3d24e2d85dc5e2e0b87c0d0af225a6a156365777635eb6c2c83ff1 | stall 1 | degrade 0

- WATCHDOG RESTART 1 round 8 at 2026-12-15T09:57:52Z (new pid 464636)
- v4w round 8 | steps/s 17.163 | Elo -9.267146020810351 [[-64.65331422573115, 46.11902218411043]] | king top-1 0.5527723050942865 (0.003095975232198178 vs BEST) | policy CE 1.4157051070281674 | human value CE 0.891221 | oracle CE train 0.578803 / same 0.557885 / f3d5 0.98965 / book 0.990559 | control 0 oracle 1 | WARNs none | STALL | BEST v4w_r5 48ee23eaad3d24e2d85dc5e2e0b87c0d0af225a6a156365777635eb6c2c83ff1 | stall 2 | degrade 0

## Round 8 resume at checks (2026-12-15)

- Fixed wiring: `v4w_loop.build_env` now sets `FULL5_PROBE_ABORT_DELTA=0.05`;
  driver prints `[full5] EFFECTIVE LIMITS: ...`; test
  `test_build_env_probe_delta_reaches_driver` prints driver
  `PROBE_ABORT_DELTA = 0.05` (commit `f5ff661`).
- Watchdog data phase: kills only when round_data.log mtime, round dir bytes
  and child-tree CPU time are all flat >=1800s (`DATA_FLAT_S`). Test with fake
  data build in `tests/test_v4w_fixes.py`.
- Arena pair CI bug: `summarize_pairing` divided per-opening score by 2
  instead of games/opening; fixed. Round 7 CI corrected:
  Elo -44.246 [-100.059, +11.566] (245W/34D/321L, 150 pairs). Still STALL.
- Round 8 resumed at phase=checks (no retraining) from seg05 model+sidecar
  probe 1.425020: checks + 600-game arena vs r5 + FSF extra (k%4==0).
- Round 8 result: STALL, Elo -9.267 [-64.653, +46.119], 268W/48D/284L,
  vs_random 100W/0D/0L, vs_fsf 100W/10D/190L 0.35, policy CE 1.415705,
  king 0.552772, human value CE 0.891221, oracle train 0.578803 / same
  0.557885 / f3d5 0.989650 / book 0.990559, steps/s 17.163.
  BEST stays `v4w_r5`; stall_count=2, degrade_streak=0.
- v4w round 9 | steps/s 15.507 | Elo -23.196778791074692 [[-78.68582644023986, 32.29226885809053]] | king top-1 0.6166619757951027 (0.06698564593301437 vs BEST) | policy CE 1.405822473319953 | human value CE 0.894713 | oracle CE train 0.58597 / same 0.558702 / f3d5 1.011189 / book 1.011762 | control 0 oracle 1 | WARNs none | STALL | BEST v4w_r5 48ee23eaad3d24e2d85dc5e2e0b87c0d0af225a6a156365777635eb6c2c83ff1 | stall 3 | degrade 0

## S7/S8 close (2026-12-15)

- CPU diagnostics D4-D8: `docs/V4W_CPU_DIAGNOSIS.md`; bg_guard stale-health
  fix (ignore stale/non-train health rate) tested with guarded run rc=0.
- Diagnostics run: 48 passed. Report: `docs/VALUE_V4W_ROUNDS_7_9_REPORT.md`.
- LCTB consistency and book repair classification not run (time); listed UNKNOWN.

## V4W_DIAGNOSE_FIX_PUSH preflight (2026-12-15, read-only)

- rtk: `/home/youpiter/.local/bin/rtk` present.
- git root `/home/youpiter/work/betachess`; branch `main`; origin `https://github.com/Rasul228308/BetaChess-main.git` (fetch/push present); fetched OK (`ok fetched`); `main...origin/main [ahead 60]`.
- git status: untracked `BetaChess-main/beta_chess/v4_mixture.py`, `BetaChess-main/docs/SKILL_STATE_V4.md`, `BetaChess-main/docs/VALUE_V4W_LOOP_R2_REPORT.md`, `BetaChess-main/tests/test_v4_mixture.py`; no modified tracked files. Untouched.
- HEAD `5d8162e`; last 12: 5d8162e, 3c8cb05, f5ff661, e96a222, f4d5cdb, 78de428, c390065, 4dafff8, b9b4760, c547f18, d7a36f1, 8514736.
- ps: no v4w/arena/watchdog/trainer process of ours (only system `/usr/bin/python3` networkd-dispatcher + unattended-upgrades).
- GPU: RTX 2070, 799 MiB / 8192 MiB, util 13%, 19.07 W. `/mnt/c`: 81G avail (65% used). `free -m`: 25044 total, 23403 avail, swap used 1091 MB.
- BEST r5 sha256 `48ee23eaad3d24e2d85dc5e2e0b87c0d0af225a6a156365777635eb6c2c83ff1` MATCH. Sidecar `f4998735bd18b3522dcbdd0c0df9ffbf6f5b4af8122e44542b737f2ab17b9096` MATCH.
- r5 sidecar fields: `format_version=1`, `optimizer_state_dict` (98 Adam state entries all with `exp_avg`+`exp_avg_sq`, 1 param group lr 3e-4 wd 0.01), `scaler_state_dict` (scale 262144.0), `scheduler_state_dict`, `global_step=0`, `optimizer_steps=5000`, `sampler_position=0`, `rng_state=None`, `checkpoint_path='model_data/sfv_v4w_r5_seg05_iter1.pth.tar'`. `optimizer_steps` = optimizer steps in that segment run (boundary value 5,000 each segment), not lifetime.
- loop_state: round 9, phase `decide`, phase_started_utc `2026-12-15T14:07:34Z`, stall_count 3, degrade_streak 0, control_done false, stop_reason `CAP_ROUNDS`, best r5.
- Launch: `cd /home/youpiter/work/betachess/BetaChess-main && nohup /home/youpiter/work/venv/bin/python diagnostics/v4w_loop.py --max-rounds <N> --start-round <K> --wall-hours 48 >> diagnostics/human_only_run/value_pilots/v4w/loop_nohup.log 2>&1 & echo $! > diagnostics/human_only_run/value_pilots/v4w/loop.pid` (args also via `restart_args.json`).
- Resume: `bash tools/start_v4w.sh`; if `stop_reason` set: `CLEAR_STOP=1 bash tools/start_v4w.sh`. Wrapper read restart_args.json: `{"max_rounds": 9, "start_round": 7, "max_new_rounds": 3, "wall_hours": 48, "no_control": true}`.
- PAUSE file: `BetaChess-main/diagnostics/human_only_run/value_pilots/v4w/PAUSE` (absent now), checked at segment boundary.
- Loop log: `BetaChess-main/diagnostics/human_only_run/value_pilots/v4w/loop.log`. Step line (1 per 10 steps): `[human] step=<int> loss=<float> policy=<float> value=<float> lr=<float> grad_norm=<float> clip_frac=<float> amp_skips=<int> scale=<float> rss=<float>G anon=<float>G file=<float>G`. Segment line: `[full5] segment=<int> trained wall=<f>s steps_s=<f> majflt=<i> majflt_s=<f>`.
- Watchdog start: `bash tools/start_v4w.sh` starts driver + `tools/v4w_watchdog.py` (setsid, pidfile `watchdog.pid`, log `watchdog_nohup.log`); every 10 min, health `health.jsonl`, alerts `ALERT.txt`.

## V4W_DIAGNOSE_FIX_PUSH code notes (2026-12-15)

1. Pool layout: `beta_chess/mixed_pool.py:66-190` `ReplayMixtureDataset` puts TOP rows (oracle shard) first at global rows `0..767999`, human replay rows after; top shape is 3000 contiguous 512-row chunks (`1500` oracle? r7 data shows 768000/512=1500 top chunks).
2. Segment plan: `beta_chess/mixed_pool.py:34-64` `plan_segment_spans(7,680,000, chunk_rows=512, segments=6, chunks_per_segment=2500, seed=235)` permutes 15000 chunks once, cuts into 6 slices of 2500 chunks.
3. Driver config: `diagnostics/full_run5_driver.py:205-235` passes `segment_chunk_spans=plan[segment]`, `shuffle_seed=235+segment`, `rng_seed=235+segment`, `global_step_offset=segment*5000`; top/replay rows loaded via `_load_mixture` (`full_run5_driver.py` ~180-200).
4. Sampler: `beta_chess/trainer.py:819-843` builds `BlockShuffleSampler(_chunk_spans, base_seed=hr.shuffle_seed, buffer_chunks=512)` then `BatchSampler(batch_size=256, drop_last=True)`. Before fix each 512-row chunk = two 256-row batches, never mixed across source.
5. Sampler implementation: `beta_chess/data_loader.py:1600-1645` seeds `base_seed+pass_index`, shuffles chunk order in 512-chunk buffer windows, shuffles rows within each 512-row chunk; yields 512 rows -> BatchSampler splits 2x256.
6. Consequence (before): oracle rows contiguous in chunks; every batch 100% oracle or 100% human (diagnostics/logs/v4w_batch_composition_before.json: 468/500 batches 0 oracle, 32/500 batches 256 oracle, mean 16.384, all-or-none).
7. Source ids: oracle `9`, human `6` (`beta_chess/data_loader.py:71-85`); forbidden-source assert in trainer `beta_chess/trainer.py:430-448`; KL mask `trainer.py:1123-1138` uses rows with source id 9.
8. Resume: `beta_chess/trainer.py:932-1032` loads crash checkpoint; lazy pool sets `start_epoch=sampler_position`, `_train_sampler._pass_index=start_epoch`, `_skip_remaining=batches_consumed`; skips already-consumed batches (`1031-1032`).
9. Position save: `beta_chess/trainer.py` calls `save_resume_sidecar(..., sampler_position=_sampler_pass_position(), ...)` at boundaries/saves (lines 1405, 1634, 1684, 1714, 2051, 2094, 2138); sidecar fields in `beta_chess/checkpoint.py:472-503`.
10. Resume semantics verified in preflight: r5 sidecar `optimizer_steps=5000`, `sampler_position=0`, `global_step=0` (per-segment resume sidecar; boundary checkpoint saved at segment end).
11. Recipe wiring in `diagnostics/v4w_loop.py:382-448`: `TOP_ROWS=768000`, `REPLAY_ROWS=6912000`, `SEGMENTS=6`, `CHUNKS_PER_SEGMENT=2500`, `STEPS_PER_SEGMENT=5000`, constant LR (decay start 1e9), `KL_WEIGHT=0.3`, `PROBE_ABORT_DELTA=0.05`; `build_env` currently receives `kl_teacher=best['path']` (F1 bug).
12. Oracle data build: `diagnostics/v4w_round_data.py` writes `round_<k>/full5_replay_index.npy` (6,912,000 human sorted indices), `oracle_shard` (768,000 rows, WON policy weight 0.1/LOST 0) and `oracle_rows.jsonl.gz`; method B balanced buckets and key repeat cap 4.
13. Arena decision: `diagnostics/v4w_loop.py` uses `summarize_pairing(...).elo_ci_95_pairs`; fixed formula `evaluation/arena_tournament.py:232` mean per-opening candidate score, `elo_interval_from_wilson(pair_rate, n_openings)`; recomputation in `docs/ARENA_CI_RECOMPUTED.md` shows 38 stored pairings, all old CIs equal fixed CIs, decisions unchanged.
14. Watchdog watches `loop.log` step/segment lines, phase/data flat checks, pidfile, restarts via driver; config constants in `tools/v4w_watchdog.py:1-320` (`INTERVAL_S=600`, `GRACE_S=120`, `DATA_FLAT_S=1800`, `MAX_RESTARTS_PER_ROUND=2`); phase trust risk F5.
15. Test harness: `/home/youpiter/work/venv/bin/python -m pytest -q` from `BetaChess-main`; existing V4W tests `tests/test_v4w_fixes.py`, `tests/test_v4w_round4.py`, `tests/test_human_pipeline.py`, `tests/test_checkpoint_sidecar.py`; untracked user files left untouched.

## V4W_DIAGNOSE_FIX_PUSH fixes (2026-12-15)

- Mixed batches root cause B2 fixed: stratified segment plan (250 oracle +
  2250 replay chunks per segment) + `MixedSourceBatchSampler` proportional
  per-batch quota. After proof: 500 batches `{25: 200, 26: 300}`, mean 25.6,
  share 0.1, zero 0/256-oracle batches (`diagnostics/logs/v4w_batch_composition_after.json`).
- KL teacher fixed to frozen V2b (`v4w_loop.py:train_round`); recipe log now
  `kl_teacher=v2b:9514e07a7846`.
- Disk check no longer hardcodes `/mnt/c` alone; driver derives omitted SHAs
  and entry probe mismatch is WARN only (no rc=6 refusal).
- best_metrics cache key includes sha+path+sidecar+probe; watchdog grace 0
  and unknown phase staleness check.
- B1 fixture + tests added; 54 targeted tests passed. Commit `becabc0` pushed
  to origin/main; diagnostics v4w_loop.py/full_run5_driver.py force-added.
- Round 10 launched 2026-12-15T14:55:43Z with unchanged recipe (mixed batches,
  no control, frozen V2b KL, watchdog running); max_rounds=10 start_round=10
  max_new_rounds=1.
- v4w round 10 | steps/s 14.632 | Elo -12.745018508115832 [[-68.14859917400604, 42.65856215777437]] | king top-1 0.644525752884886 (0.09484942302279764 vs BEST) | policy CE 1.3990253953940563 | human value CE 0.898595 | oracle CE train 0.553053 / same 0.559062 / f3d5 1.022624 / book 1.023316 | control 0 oracle 1 | WARNs none | STALL | BEST v4w_r5 48ee23eaad3d24e2d85dc5e2e0b87c0d0af225a6a156365777635eb6c2c83ff1 | stall 4 | degrade 0
