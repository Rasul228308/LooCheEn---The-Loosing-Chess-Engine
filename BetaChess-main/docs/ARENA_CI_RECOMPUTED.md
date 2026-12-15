# Arena Elo CI recomputation (fixed pair denominator f5ff661)

Source: all stored arena JSON with game_results. Fixed formula: pair_scores=[mean(v) per opening], pair_rate=mean(pair_scores), Elo CI=elo_interval_from_wilson(pair_rate, n_openings). Decision rule: hi<0 DEGRADE; elo>0 IMPROVE; else STALL.

Summary: 38 stored pairings recomputed. Old CI == fixed CI for all 38 (stored r7-r9 metadata was already regenerated with the fixed formula; rounds 1-6 have 2 games/opening so /2.0 == /len(v)). Round decisions unchanged: r1/r2 IMPROVE, r3 IMPROVE, r4 STALL, r5 IMPROVE, r6 STALL, r7/r8/r9 STALL. No decision changed.

| file | candidate | baseline | games | pairs | old CI | new CI | old pair_rate | new pair_rate | new Elo | decision |
|---|---|---|---:|---:|---|---|---:|---:|---:|---|
| diagnostics/human_only_run/value_pilots/v4w/inference_best_vs_full4.json | best | full4 | 300 | 150 | [69.14, 187.44] | [69.14, 187.44] | 0.6766666666666666 | 0.6766666666666666 | 128.28972145878723 |  |
| diagnostics/human_only_run/value_pilots/v4w/inference_best_vs_v2b.json | best | v2b | 300 | 150 | [31.57, 145.91] | [31.57, 145.91] | 0.625 | 0.625 | 88.73949984654251 |  |
| diagnostics/human_only_run/value_pilots/v4w/round_1/arena_best.json | v4w_r1 | best | 300 | 150 | [-11.57, 100.06] | [-11.57, 100.06] | 0.5633333333333334 | 0.5633333333333334 | 44.246163583163714 | IMPROVE->IMPROVE same |
| diagnostics/human_only_run/value_pilots/v4w/round_2/arena_best.json | v4w_r2 | best | 300 | 150 | [-13.87, 97.66] | [-13.87, 97.66] | 0.56 | 0.56 | 41.89414020800522 | IMPROVE->IMPROVE same |
| diagnostics/human_only_run/value_pilots/v4w/round_3/arena_best.json | v4w_r3 | best | 300 | 150 | [4.63, 117.05] | [4.63, 117.05] | 0.5866666666666667 | 0.5866666666666667 | 60.83639306076589 | IMPROVE->IMPROVE same |
| diagnostics/human_only_run/value_pilots/v4w/round_4/arena_best.json | v4w_r4 | best | 300 | 150 | [-82.22, 28.84] | [-82.22, 28.84] | 0.46166666666666667 | 0.46166666666666667 | -26.689101306661755 | STALL->STALL same |
| diagnostics/human_only_run/value_pilots/v4w/round_5/arena_best.json | v4w_r5 | best | 300 | 150 | [-44.97, 65.82] | [-44.97, 65.82] | 0.515 | 0.515 | 10.426196175570936 | IMPROVE->IMPROVE same |
| diagnostics/human_only_run/value_pilots/v4w/round_6/arena_best.json | v4w_r6 | best | 300 | 150 | [-55.37, 55.37] | [-55.37, 55.37] | 0.5 | 0.5 | -0.0 | STALL->STALL same |
| diagnostics/human_only_run/value_pilots/v4w/round_7/arena_best.json | v4w_r7 | best | 600 | 150 | [-100.06, 11.57] | [-100.06, 11.57] | 0.43666666666666665 | 0.43666666666666665 | -44.24616358316374 | STALL->STALL same |
| diagnostics/human_only_run/value_pilots/v4w/round_8/arena_best.json | v4w_r8 | best | 600 | 150 | [-64.65, 46.12] | [-64.65, 46.12] | 0.4866666666666667 | 0.4866666666666667 | -9.267146020810351 | STALL->STALL same |
| diagnostics/human_only_run/value_pilots/v4w/round_9/arena_best.json | v4w_r9 | best | 600 | 150 | [-78.69, 32.29] | [-78.69, 32.29] | 0.4666666666666667 | 0.4666666666666667 | -23.196778791074692 | STALL->STALL same |
| diagnostics/logs/arena_full2_vs_full1.json | full2 | full1 | 300 | 150 | [-27.69, 83.40] | [-27.69, 83.40] | 0.54 | 0.54 | 27.85437125655782 |  |
| diagnostics/logs/arena_full2_vs_iter236.json | full2 | iter236 | 300 | 150 | [93.29, 214.99] | [93.29, 214.99] | 0.7083333333333334 | 0.7083333333333334 | 154.1403525456069 |  |
| diagnostics/logs/arena_full3_vs_full2.json | full3 | full2 | 300 | 150 | [-39.20, 71.65] | [-39.20, 71.65] | 0.5233333333333333 | 0.5233333333333333 | 16.225445977668766 |  |
| diagnostics/logs/arena_full3_vs_iter236.json | full3 | iter236 | 300 | 150 | [82.99, 203.16] | [82.99, 203.16] | 0.695 | 0.695 | 143.07398609733116 |  |
| diagnostics/logs/arena_full4_vs_full1_full2.json | full4 | full1 | 300 | 150 | [23.31, 136.98] | [23.31, 136.98] | 0.6133333333333333 | 0.6133333333333333 | 80.14393351304716 |  |
| diagnostics/logs/arena_full4_vs_full1_full2.json | full4 | full2 | 300 | 150 | [-55.37, 55.37] | [-55.37, 55.37] | 0.5 | 0.5 | -0.0 |  |
| diagnostics/logs/arena_full4_vs_full3.json | full4 | full3 | 300 | 150 | [-34.59, 76.34] | [-34.59, 76.34] | 0.53 | 0.53 | 20.87120466602867 |  |
| diagnostics/logs/arena_full4_vs_iter236.json | full4 | iter236 | 300 | 150 | [132.66, 261.50] | [132.66, 261.50] | 0.7566666666666667 | 0.7566666666666667 | 197.08119882906684 |  |
| diagnostics/logs/arena_tournament_full1_vs_iter235.json | full1 | iter235 | 300 | 150 | [74.14, 193.08] | [74.14, 193.08] | 0.6833333333333333 | 0.6833333333333333 | 133.61210230676264 |  |
| diagnostics/logs/arena_tournament_full1_vs_iter236.json | full1 | iter236 | 300 | 150 | [48.31, 164.22] | [48.31, 164.22] | 0.6483333333333333 | 0.6483333333333333 | 106.26685841120597 |  |
| diagnostics/logs/arena_tournament_full1_vs_pilotA.json | full1 | pilotA | 300 | 150 | [-36.90, 73.99] | [-36.90, 73.99] | 0.5266666666666666 | 0.5266666666666666 | 18.54749702854643 |  |
| diagnostics/logs/arena_tournament_iter3_vs_iter235.json | iter3 | iter235 | 300 | 150 | [16.27, 129.43] | [16.27, 129.43] | 0.6033333333333334 | 0.6033333333333334 | 72.85264539066156 |  |
| diagnostics/logs/arena_tournament_pilotA_vs_iter235.json | pilotA | iter235 | 300 | 150 | [39.90, 154.98] | [39.90, 154.98] | 0.6366666666666667 | 0.6366666666666667 | 97.4427477228416 |  |
| diagnostics/logs/full5_arena_vs_full4_s235.json | full5 | full4 | 300 | 150 | [-62.33, 48.43] | [-62.33, 48.43] | 0.49 | 0.49 | -6.94963842776909 |  |
| diagnostics/logs/full5_arena_vs_full4_s236.json | full5 | full4 | 300 | 150 | [-82.22, 28.84] | [-82.22, 28.84] | 0.46166666666666667 | 0.46166666666666667 | -26.689101306661755 |  |
| diagnostics/logs/full5_arena_vs_iter236.json | full5 | iter236 | 300 | 150 | [102.48, 225.66] | [102.48, 225.66] | 0.72 | 0.72 | 164.06978603561973 |  |
| diagnostics/logs/s8_v2_calibrated_arena.json | cand | base | 300 | 150 | [-51.89, 58.84] | [-51.89, 58.84] | 0.505 | 0.505 | 3.474471674037067 |  |
| diagnostics/logs/s8_v3_value_ablation.json | cand | base | 300 | 150 | [-424.44, -256.97] | [-424.44, -256.97] | 0.12333333333333334 | 0.12333333333333334 | -340.7016097691052 |  |
| diagnostics/logs/search_forced_p1_fc_400.json | cand | base | 300 | 150 | [-56.53, 54.21] | [-56.53, 54.21] | 0.49833333333333335 | 0.49833333333333335 | -1.1581229077654829 |  |
| diagnostics/logs/search_forced_p2_solver_400.json | cand | base | 300 | 150 | [-56.53, 54.21] | [-56.53, 54.21] | 0.49833333333333335 | 0.49833333333333335 | -1.1581229077654829 |  |
| diagnostics/logs/search_forced_p3_both_400.json | cand | base | 300 | 150 | [-56.53, 54.21] | [-56.53, 54.21] | 0.49833333333333335 | 0.49833333333333335 | -1.1581229077654829 |  |
| diagnostics/logs/search_forced_p4_both_1600.json | cand | base | 300 | 150 | [-62.33, 48.43] | [-62.33, 48.43] | 0.49 | 0.49 | -6.94963842776909 |  |
| diagnostics/logs/search_forced_p5_timematch.json | cand | base | 300 | 150 | [-25.39, 85.76] | [-25.39, 85.76] | 0.5433333333333333 | 0.5433333333333333 | 30.186814899020405 |  |
| diagnostics/logs/sfv_s6_arena_V0_vs_full4.json | V0 | full4 | 300 | 150 | [-72.82, 38.05] | [-72.82, 38.05] | 0.475 | 0.475 | -17.386277512436106 |  |
| diagnostics/logs/sfv_s6_arena_V1_vs_full4.json | V1 | full4 | 300 | 150 | [-64.65, 46.12] | [-64.65, 46.12] | 0.4866666666666667 | 0.4866666666666667 | -9.267146020810351 |  |
| diagnostics/logs/sfv_s6_arena_V2b_vs_full4.json | V2b | full4 | 300 | 150 | [15.11, 128.18] | [15.11, 128.18] | 0.6016666666666667 | 0.6016666666666667 | 71.64372038300812 |  |
| diagnostics/logs/sfv_s6_arena_V3_vs_full4.json | V3 | full4 | 300 | 150 | [-1.17, 110.94] | [-1.17, 110.94] | 0.5783333333333334 | 0.5783333333333334 | 54.88358144602233 |  |
