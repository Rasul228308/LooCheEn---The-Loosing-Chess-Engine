# Play-strength diagnostics (2026-11-26)
Inference only: no training, no promotion. The only download is the approved
Fairy-Stockfish binary in D6. Arena: 150 seeded
validation openings x both colours, 400 reads, tau 0.5 first 8 plies then argmax.
## D1 sanity, 100 games vs uniform-random legal mover
| model / mover | W/D/L | score | Elo [95% CI over pairs] |
|---|---|---|---|
| full4 MCTS 400 | 98/1/1 | 0.985 | +726.9 [+387.5, +1066.4] |
| full4 policy argmax | 48/6/46 | 0.510 | +6.9 [-88.2, +102.1] |
| full5_seg02 MCTS 400 | 98/0/2 | 0.980 | +676.1 [+372.3, +979.8] |
| full5_seg02 policy argmax | 49/5/46 | 0.515 | +10.4 [-84.7, +105.6] |

Non-wins with FEN+PGN: `diagnostics/logs/full5_d1_nonwins.txt`. MCTS loses 1 and
draws 1 (full4), loses 2 (full5); raw policy is ~1-2% above random.
## D2 search ablation, 300 games/pairing
W/D/L and Elo are for the candidate against the baseline; every row is full4
unless stated. The last two rows use MCTS 1600 as the baseline.
| candidate | baseline | W/D/L | score | Elo [95% CI over pairs] |
|---|---|---|---|---|
| policy argmax, 0 reads | full4 MCTS 400 | 6/7/287 | 0.032 | -594.2 [-747.9, -440.5] |
| MCTS 400, value q forced 0 | full4 MCTS 400 | 19/38/243 | 0.127 | -335.4 [-418.2, -252.6] |
| MCTS 100 | full4 MCTS 400 | 8/37/255 | 0.088 | -405.5 [-502.2, -308.8] |
| MCTS 400 | MCTS 1600 | 35/16/249 | 0.143 | -310.6 [-389.2, -231.9] |
| MCTS 100 | MCTS 1600 | 2/22/276 | 0.043 | -537.6 [-670.8, -404.3] |

Search helps monotonically (100 < 400 < 1600); the 400-vs-1600 row scores the
400 candidate at 0.143, so 1600 is the stronger setting. Value q=0 costs 335 Elo
inside search.
## D3 value head
Target: final result from the side to move (`wdl_stm` +1/0/-1), identical at every
ply, no discount, no oracle. Loss: 3-class CE of `value_logits` against the one-hot
class (`z>0.5` win, `z<-0.5` loss, else draw), weight 0.5 x `value_weight`, where
`value_weight = outcome_reliability x lambda_h`, `lambda_h=0.035`
(`beta_chess/human_loader.py:60-64`, `beta_chess/loss.py:161-166`, `config.py:116`).

| model | value CE | const CE | sign acc | AUC | ECE(5) | weight |
|---|---|---|---|---|---|---|
| full1 | 0.904969 | 0.823273 | 0.6357 | 0.7306 | 0.0979 | 0.031205 |
| full2 | 0.909848 | 0.823273 | 0.6392 | 0.7350 | 0.0997 | 0.031205 |
| full4 | 0.901960 | 0.823273 | 0.6388 | 0.7344 | 0.1012 | 0.031205 |
| full5_seg02 | 0.906868 | 0.823273 | 0.6371 | 0.7328 | 0.1004 | 0.031205 |
| iter236 | 0.968545 | 0.823273 | 0.5843 | 0.6632 | 0.1157 | n/a |
| pilotA | 0.913466 | 0.823273 | 0.6332 | 0.7274 | 0.1047 | 0.031205 |

`weight` = mean dataset value weight (`reliability x 0.035`); effective coefficient
= 0.015603. iter236 is a production self-play lineage, not lambda_h; its exact
source mix is not in-repo. full4 by ply (value CE/const/AUC): 1-10 0.961/0.788/0.581,
11-30 0.910/0.789/0.711, 31-60 0.855/0.822/0.809, 61+ 0.923/1.114/0.777; by pieces:
1-6 0.900/1.058/0.797, 7-12 0.853/0.830/0.816, 13+ 0.915/0.789/0.697. Every model
is worse than a constant class-frequency predictor in every ply bucket, beating it
only at 61+ plies and <=6 pieces. AUC 0.73 shows ranking signal, calibration is poor
(ECE ~0.10; predicted 0.47 vs observed 0.69). iter236 is worst. Train sample (200,000
rows): full4 0.8983, full5 0.9043 vs constant 0.8145; value CE/game-length corr 0.305.
## D4 policy by phase (validation, decision rows, forced excluded)
| model | CE | top1 | top5 | p(played), ply 1-10 |
|---|---|---|---|---|
| full1 | 1.4400 | 0.5117 | 0.8351 | 0.5417 |
| full2 | 1.4326 | 0.5131 | 0.8374 | 0.5426 |
| full4 | 1.4255 | 0.5151 | 0.8407 | 0.5512 |
| full5_seg02 | 1.4455 | 0.5107 | 0.8368 | 0.5521 |
| iter236 | 2.3879 | 0.3570 | 0.6829 | 0.4891 |
| pilotA | 1.5047 | 0.4885 | 0.8152 | 0.5442 |

full4 / full5 CE (top1) by ply: 1-10 1.102/1.145 (0.518/0.510), 11-30 0.920/0.933
(0.535/0.529), 31-60 0.973/0.975 (0.495/0.494), 61+ 1.164/1.159 (0.495/0.493).
By legal moves: 2-3 0.637/0.644 (0.680/0.677), 4-8 1.165/1.170 (0.543/0.540),
9-16 1.581/1.587 (0.471/0.472), 17+ 1.829/1.866 (0.443/0.436). By captures
available: 0 1.621/1.644 (0.471/0.467), exactly 1 = forced single move (CE 0),
>=2 0.788/0.797 (0.634/0.629). Policy is best with few legal moves and degrades
with branching; no-capture positions are hardest.
## D5 play settings in the repo
`tools/play.py` is the only interactive entry: default `--reads 75`, eval-mode
`UCT_search`, argmax of the visit policy, no temperature sampling, no Dirichlet
noise, standard Antichess start, `--max-fullmoves 120`. Self-play uses
`play_eval_game` (tau 0.5 for 8 plies then argmax, noise off); no GUI or UCI wrapper.
Recommended default (proposal only; `tools/play.py` unchanged): `--reads 400`.
At 400 reads the measured interactive mean is 0.064 s/move versus 0.059 s at 75
(S1, `diagnostics/logs/full4_play_timing.json`); 400 is the arena reference and
the D2 search ablation shows 100 < 400 < 1600, so 400 buys most of the search
gain without the 1600/6400 latency. Keep 75 only for quick casual play.
## D6 absolute ladder (Fairy-Stockfish installed 2026-11-26)
- Fairy-Stockfish 14 (GPLv3), official release asset
  `fairy_sf_14/fairy-stockfish_x86-64`, 2,337,696 bytes, sha256
  `ab6b85823152e78654092dc2fbb154956a559c6ef0455d728268544390ee150f`;
  installed only at `tools/third_party/fairy-stockfish_x86-64`, no system install.
  Provenance and UCI check: `tools/third_party/README.md`.
- UCI: `setoption name UCI_Variant value antichess`; verify `uci` prints
  `id name Fairy-Stockfish 14`; ladder at `go nodes 1`, `10`, `100`, `1,000`.
- Same 150-opening paired protocol as D2. GPLv3 affects redistribution only.

## D7 absolute ladder result (Fairy-Stockfish 14, 2026-11-26)
300 games per rung (150 openings x both colours), max 120 fullmoves, full4 tau
0.5 first 8 plies then argmax, FSF deterministic at fixed nodes, seed0 3000,
wall 2186.5 s. Score is from full4's perspective; the Elo column converts the
paired score for continuity with D1/D2. This is a rung ladder, not an Elo
estimate.
| full4 reads | FSF nodes | W/D/L | score | Elo [95% CI over pairs] |
|---|---|---|---|---|
| 400 | 1 | 204/5/91 | 0.6883 | +137.6 [+77.9, +197.4] |
| 400 | 10 | 219/6/75 | 0.7400 | +181.7 [+118.7, +244.7] |
| 400 | 100 | 180/6/114 | 0.6100 | +77.7 [+21.0, +134.5] |
| 400 | 1,000 | 24/6/270 | 0.0900 | -401.9 [-497.8, -306.0] |
| 1600 | 1 | 270/3/27 | 0.9050 | +391.6 [+297.9, +485.2] |
| 1600 | 10 | 262/1/37 | 0.8750 | +338.0 [+254.8, +421.3] |
| 1600 | 100 | 253/2/45 | 0.8467 | +296.8 [+220.3, +373.4] |
| 1600 | 1,000 | 78/5/217 | 0.2683 | -174.3 [-236.7, -111.8] |

First rung with score <= 0.5: FSF n1000 for both 400 and 1600. First rung with
any non-win: FSF n1 for both. The n1/n10/n100 rungs are non-monotonic (400 peaks
at n10, 1600 declines from n1 to n100), so read the ladder as fixed-node rungs,
not a smooth strength curve. At n1000 full4 still wins some games but loses the
match at both read budgets; 1600 reads is stronger at every rung.

Full5 context: lite-B gate failed (CE 1.445534 > 1.420459; Elo CI lower -40.1); `docs/FULL_RUN5_REPORT.md`.
