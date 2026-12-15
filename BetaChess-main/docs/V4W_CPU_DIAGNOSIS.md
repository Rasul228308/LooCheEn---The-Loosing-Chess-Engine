# V4W CPU diagnostics D4-D8 (inference only)

generated 2026-12-15T14:33:52Z

## D4 realized composition r3-r6
- simulated batches 1200: oracle share mean 0.0900 min 0.000 max 1.000 (pure oracle 0.090, zero oracle 0.910)
- implication: batches are chunk-pure (512-row chunks), so oracle rows arrive as whole batches, not 10% mixed in every batch.

- r3: rows 768000 unique 2142 mean 358.54 max 427 won 384000/lost 384000 won_target 384000 no_target 0 overlap_prev - trees {'e3b5.done': 384000, 'e3Nc6.done': 384000} ply {'11-20': 766510, '1-10': 1490}
- r4: rows 768000 unique 21622 mean 35.52 max 69 won 384000/lost 384000 won_target 384000 no_target 0 overlap_prev 0 trees {'e3b5.done': 697625, 'e3Nc6.done': 70375} ply {'11-20': 758846, '1-10': 9154}
- r5: rows 768000 unique 8952 mean 85.79 max 123 won 384000/lost 384000 won_target 384000 no_target 0 overlap_prev 0 trees {'e3b5.done': 762131, 'e3Nc6.done': 5869} ply {'11-20': 756295, '1-10': 11705}
- r6: rows 768000 unique 2060 mean 372.82 max 434 won 384000/lost 384000 won_target 384000 no_target 0 overlap_prev 0 trees {'e3b5.done': 768000} ply {'11-20': 768000}

## D5 oracle CE vs Elo (n<=5 Elo-known models; r1/r2 Elo UNKNOWN)
- f3d5_all: V2b ce3 0.9987 auc 0.000 elo 0.0, r1 ce3 0.9753 auc 0.000 elo None, r2 ce3 1.0063 auc 0.000 elo None, r3 ce3 1.0170 auc 0.000 elo 60.836, r4 ce3 1.0001 auc 0.000 elo -26.689, r5 ce3 1.0076 auc 0.000 elo 10.426, r6 ce3 0.9962 auc 0.000 elo -0.0
- book_clean: V2b ce3 0.9996 auc 0.000 elo 0.0, r1 ce3 0.9760 auc 0.000 elo None, r2 ce3 1.0067 auc 0.000 elo None, r3 ce3 1.0179 auc 0.000 elo 60.836, r4 ce3 1.0014 auc 0.000 elo -26.689, r5 ce3 1.0082 auc 0.000 elo 10.426, r6 ce3 0.9969 auc 0.000 elo -0.0
- same_tree: V2b ce3 0.5761 auc 1.000 elo 0.0, r1 ce3 0.5548 auc 1.000 elo None, r2 ce3 0.5558 auc 1.000 elo None, r3 ce3 0.5693 auc 1.000 elo 60.836, r4 ce3 0.5571 auc 1.000 elo -26.689, r5 ce3 0.5632 auc 1.000 elo 10.426, r6 ce3 0.5642 auc 1.000 elo -0.0
- f3d5_v2: V2b ce3 0.6463 auc 0.999 elo 0.0, r1 ce3 0.6992 auc 0.979 elo None, r2 ce3 0.6622 auc 0.993 elo None, r3 ce3 0.6661 auc 0.994 elo 60.836, r4 ce3 0.6348 auc 0.996 elo -26.689, r5 ce3 0.6224 auc 0.999 elo 10.426, r6 ce3 0.6519 auc 0.997 elo -0.0
- oracle_train20k: V2b ce3 0.6376 auc 0.999 elo 0.0, r1 ce3 0.5936 auc 1.000 elo None, r2 ce3 0.5971 auc 1.000 elo None, r3 ce3 0.6217 auc 1.000 elo 60.836, r4 ce3 0.5865 auc 1.000 elo -26.689, r5 ce3 0.6083 auc 1.000 elo 10.426, r6 ce3 0.6097 auc 1.000 elo -0.0
- correlations CE-vs-Elo: {'f3d5_all': {'pearson_ce_vs_elo': 0.8611244660715497, 'n': 5}, 'book_clean': {'pearson_ce_vs_elo': 0.8523550271301337, 'n': 5}, 'same_tree': {'pearson_ce_vs_elo': 0.4451190083011247, 'n': 5}, 'f3d5_v2': {'pearson_ce_vs_elo': 0.6331511271828912, 'n': 5}, 'oracle_train20k': {'pearson_ce_vs_elo': 0.49509365864012406, 'n': 5}}
- implication: n too small and sets are turn-proxy; no causal oracle CE -> Elo link.

## D6 per-tree / per-ply coverage (BEST r5, 2000 round_8 pool rows)
- per_tree: {'c3e5.rev': {'n': 300, 'ce3': 0.6185641374190648}, 'e3Nc6.done': {'n': 2, 'ce3': 0.564458817243576}, 'e3b5.done': {'n': 85, 'ce3': 0.597267216794631}, 'e3c5.done': {'n': 1075, 'ce3': 0.614182541093161}, 'e3c6.done': {'n': 25, 'ce3': 0.5939593052864075}, 'e3e6.done': {'n': 61, 'ce3': 0.6193677157652183}, 'e3g5.done': {'n': 333, 'ce3': 0.5760541610173635}, 'easy12.done': {'n': 119, 'ce3': 0.5839439390086326}}
- per_ply: {'11-20': {'n': 465, 'ce3': 0.6749617576599121}, '21-30': {'n': 874, 'ce3': 0.601230731204118}, '31+': {'n': 661, 'ce3': 0.5632753483105716}}
- implication: worst cells finite sample; held-out eval is only one tree (f3d5_new.proof), so tree generalisation UNKNOWN.

## D7 tie-free king top-1 (log-only, 20k validation rows)
- {'V2b': {'sample_rows': 20000, 'king_rows': 104, 'king_top1': 0.6634615384615384, 'tie_free_king_top1': 0.6634615384615384, 'tie_free_frac': 1.0, 'seconds': 96.1}, 'r3': {'sample_rows': 20000, 'king_rows': 104, 'king_top1': 0.5480769230769231, 'tie_free_king_top1': 0.5480769230769231, 'tie_free_frac': 1.0, 'seconds': 105.5}, 'r5': {'sample_rows': 20000, 'king_rows': 104, 'king_top1': 0.5576923076923077, 'tie_free_king_top1': 0.5576923076923077, 'tie_free_frac': 1.0, 'seconds': 103.6}, 'definition': 'tie-free = legal policy top-1 probability strictly greater than all other legal actions; sample 20k validation rows (old 60.66% queen+king legal-tie mask not reproducible from code, UNKNOWN)'}
- implication: tie-free metric is a different definition than the old 60.66% queen+king legal tie; old exact number UNKNOWN.

## D8 arena search (rounds 7-9, 600 games each)
- {'r7': {'games': 600, 'candidate_forced_root_shortcuts': 5726, 'candidate_reads_saved_total': 2290400, 'candidate_reads_saved_per_game': 3817.3333333333335, 'baseline_reads_saved_total': 2200000, 'candidate_moves': 15106}, 'r8': {'games': 600, 'candidate_forced_root_shortcuts': 5658, 'candidate_reads_saved_total': 2263200, 'candidate_reads_saved_per_game': 3772.0, 'baseline_reads_saved_total': 2216000, 'candidate_moves': 15249}, 'r9': {'games': 600, 'candidate_forced_root_shortcuts': 5647, 'candidate_reads_saved_total': 2258800, 'candidate_reads_saved_per_game': 3764.6666666666665, 'baseline_reads_saved_total': 2213600, 'candidate_moves': 15419}, 'legal_move_histogram': {'1': {'plies': 33605, 'frac': 0.3673199470963088}, '2': {'plies': 8696, 'frac': 0.09505175598718944}, '3': {'plies': 4120, 'frac': 0.04503372063790484}, '4+': {'plies': 45066, 'frac': 0.492594576278597}}, 'plies_total': 91487}
- implication: forced-root fast path saves ~3.7k reads/game candidate and removes UCT_search calls on 1-legal roots.

