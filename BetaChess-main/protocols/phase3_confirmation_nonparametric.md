# Phase-2.6 Confirmation Protocol (nonparametric) — FROZEN

> Phase 3 (training/final GPU match) remains BLOCKED until this commit + OC gate are reviewed and execution is explicitly approved.

## method

```json
"phase_2_6_fixed_budget_paired_noninferiority"
```

## decision_rule

```json
"one-sided 95% LCB (bootstrap 5th percentile) of mean(Y) > mu(-10)"
```

## mu_minus_10

```json
0.48561281583400134
```

## budget_pairs

```json
2000
```

## bootstrap

```json
{
  "fen_counts": {
    "1Bb1kbnr/1pp1pppp/8/8/8/3P2P1/2P2P1P/Rq1QKB1R w - - 0 1": 34,
    "1Q6/1P2p2p/8/8/8/R7/2r5/8 b - - 0 1": 34,
    "1Q6/4p3/6p1/3p1k2/8/8/6K1/8 w - - 1 1": 34,
    "1Q6/8/8/8/2p1p3/8/8/6N1 b - - 0 1": 34,
    "1Q6/8/8/8/2p3N1/3p3N/8/8 b - - 0 1": 34,
    "1R6/7p/8/4p1b1/7p/8/8/8 b - - 1 1": 34,
    "1R6/8/8/8/4p3/2p3P1/P7/8 w - - 0 1": 34,
    "1R6/p7/8/2p1p3/8/7p/K6P/8 w - - 0 1": 34,
    "1R6/p7/8/2p5/8/7p/4p2P/K7 w - - 0 1": 34,
    "1k4n1/1p1r4/7p/8/1P1p1Pbp/8/3P1P2/2B5 w - - 1 1": 34,
    "1k6/3p4/8/8/8/4p3/7K/1N4N1 w - - 6 1": 34,
    "1n1b2n1/7r/1p3p2/4p2p/2p1PP2/6PP/1r1P3R/1NBK2N1 w - - 0 1": 34,
    "1n1b2n1/r6r/1p3p2/4p2p/2p1P3/5PPP/1P1P4/1NBK2NR b - - 1 1": 34,
    "1n1k1bn1/4pp2/3B3r/1p5p/3P4/3R3P/2PP1K2/1N5R b - - 0 1": 34,
    "1n1q2n1/r2p1k1Q/7p/p1p1p2P/8/2P3P1/PP2PP2/RNB1K2b b - - 0 1": 34,
    "1n1q4/1p2pk2/3p1pp1/8/R1P5/3P1P2/1P4PR/1N1K2N1 b - - 0 1": 34,
    "1n1q4/2p1pk2/3p4/1p6/7R/4PP2/RP1P4/1NB1K1N1 b - - 0 1": 34,
    "1n1qkbn1/2p1p1p1/3p4/1P6/3P1P1R/8/1P2P3/1Q2KBN1 b - - 0 1": 34,
    "1n1r1n2/3p4/7p/3k1p1P/3r4/8/8/1K6 w - - 4 1": 34,
    "1n2N3/6pp/8/8/8/6PP/5n2/7R b - - 1 1": 33,
    "1n2k1n1/3Bq3/4p2b/4Nppp/N7/1P2P3/2PP2PP/2Q1K2R b - - 0 1": 33,
    "1n2k1n1/r4p2/p1b1p3/1ppp4/8/1PP5/P3PPP1/4KBNR w - - 8 1": 34,
    "1n2k1nr/6bp/p3b3/2p3p1/1P2P3/2P5/5PPP/1N2K1R1 b - - 0 1": 33,
    "1n2k3/1p6/4b2n/5p2/8/1PP2P2/4P3/1N2K3 w - - 0 1": 33,
    "1n2k3/4pp2/2bp3n/1p6/8/1P1P4/3KPPP1/5B2 w - - 0 1": 33,
    "1n2k3/p1p1b1rp/1p3p2/6p1/8/1P1P4/PKP2P1P/RN1Q2NR w - - 2 1": 33,
    "1n2kbB1/1p2p1p1/3p4/2p5/8/rP1PP3/5P2/RNBQK1N1 w - - 0 1": 33,
    "1n2kbnr/2pp3p/4p1p1/1p6/4P3/8/PPPP1PP1/RNB2R2 w - - 0 1": 33,
    "1n6/1b1kb1pr/5p2/1p6/8/6P1/2K1PP2/5B2 b - - 3 21": 33,
    "1nb2b1r/3k2pp/5p1n/1p6/8/6P1/3KPP1P/5B1R b - - 1 16": 33,
    "1nb2b1r/3k2pp/5p2/1p6/8/6P1/2K1PP2/5B1R b - - 0 18": 33,
    "1nb2b1r/3k2pp/5p2/1p6/8/6n1/2K1PP1P/5B1R w - - 0 18": 33,
    "1nb4r/3k3p/4pp2/8/2P5/8/6PP/4K3 b - - 0 18": 33,
    "1nb5/3kb1pr/5p2/1p6/8/6P1/2K1PP2/5B2 w - - 0 20": 33,
    "1r2qbnr/p2kp1pp/6p1/4P3/1p6/8/P1PP2KP/R2Q3R b - - 0 16": 33,
    "1r2qbnr/pb1kpppp/6N1/4P3/1p6/8/P1PP2PP/R2QK2R b - - 4 14": 33,
    "2q2b1r/p5pp/5kp1/8/8/8/P4K1P/R6R b - - 1 23": 33,
    "4qb1r/p2kp1pp/5np1/4P3/1Q6/8/P5KP/R6R b - - 0 20": 33,
    "4qb1r/p2kp1pp/5np1/4P3/1p6/8/P2Q2KP/R6R w - - 1 20": 33,
    "4qbnr/p2kp1pp/6p1/4P3/1p6/8/P1rP2KP/R2Q3R b - - 1 18": 33,
    "5b2/p5pr/5k2/6p1/8/8/P7/2R5 w - - 0 33": 33,
    "6r1/3k3P/2n2P2/8/8/4p1p1/8/8 b - - 0 29": 33,
    "6r1/3k4/2n2P1P/8/8/4p1p1/8/8 w - - 0 29": 33,
    "6r1/3k4/2n2P2/7P/4p3/6p1/8/8 w - - 0 28": 33,
    "8/1b1kb1p1/n7/1p3P2/8/8/3r4/8 b - - 0 28": 33,
    "8/8/8/8/p7/7Q/8/8 w - - 0 46": 33,
    "8/p5r1/5p2/P5p1/8/8/8/8 b - - 0 39": 33,
    "8/p5r1/P7/5pp1/8/8/8/8 b - - 0 40": 33,
    "8/p7/8/8/5Qp1/8/8/8 b - - 0 43": 33,
    "8/pP6/8/5pp1/8/8/8/8 b - - 0 41": 33,
    "r1b1qbnr/p2kpppp/8/4P3/1p6/8/P1PPN1PP/R2QK2R b - - 0 12": 33,
    "r1bq1bnr/p2kpppp/p7/3p4/8/N3PP2/P1PP2PP/R2QK1NR w - - 1 8": 33,
    "r1bqkbnr/p3pppp/p7/3p4/8/N3P3/P1PP1PPP/R2QK1NR w - - 0 7": 33,
    "rnb1k1nr/pp1p1ppp/4p3/q1p5/P3PP2/8/2PN2PP/R1BQKBNR w - - 1 6": 33,
    "rnb1kbnr/1pqpp1pp/5p2/8/1p6/2P3P1/PP1PPP1P/R1BQKB1R b - - 0 8": 33,
    "rnbqk1nr/pp1p1ppp/4p3/2p5/P3P3/8/2PN1PPP/R1BQKBNR w - - 0 5": 33,
    "rnbqk1nr/pppp1ppp/4p3/8/P3P3/8/2PN1PPP/R1BQKBNR b - - 0 4": 33,
    "rnbqkbnr/1p1pp1pp/2p2p2/p7/8/N5PN/PPPPPP1P/R1BQKB1R w - - 0 4": 33,
    "rnbqkbnr/1p1pp1pp/5p2/p7/1p6/3N2P1/PPPPPP1P/R1BQKB1R b - - 1 6": 33,
    "rnbqkbnr/pp1ppppp/8/2p5/8/4P3/PPPPBPPP/RNBQK1NR b - - 1 2": 33
  },
  "fen_strata": 60,
  "inner_b": 500,
  "quantile": 0.05,
  "scheme": "stratified complete-pairs-within-fixed-FEN percentile bootstrap"
}
```

## fen_schedule

```json
{
  "fen_file_sha256": "e147350ffc47f2350b9153d4226e06929f8cfa301a8a3ee6203b6ad59b21f6b5",
  "num_fens": 60,
  "ordered_fen_schedule_sha256": "4665424962a01c889da7186d343508cda76c854866683f95f522bfd8f1994daf",
  "seed": 20260926,
  "total_pairs": 2000
}
```

## oc_dgp

```json
{
  "base": "empirical q0(S) from retained near-equal opening-bridge cohort",
  "cohort_pairs": 1300,
  "ordered_outcome_generation": "frozen empirical P(X,Y|S)",
  "scope": "SIMULATION ONLY \u2014 not a Phase-3 likelihood; never fit to Phase-3 data",
  "shift": "q_theta(S) ~ q0(S)*exp(theta*S), E[S/2]=mu(Delta) for EVERY scenario incl. Delta=0",
  "theta_by_scenario": {}
}
```

## oc

```json
{
  "high_split_stress": {
    "candidate_mean_score": 0.5,
    "clear_fraction": 0.826,
    "clear_lower95": 0.806281,
    "clear_upper95": 0.845719,
    "clears": 826,
    "n_replicates": 1000,
    "nine_cell_table": {
      "DD": 0.02,
      "DL": 0.045,
      "DW": 0.045,
      "LD": 0.045,
      "LL": 0.1,
      "LW": 0.3,
      "WD": 0.045,
      "WL": 0.3,
      "WW": 0.1
    },
    "p_wl_or_lw": 0.6,
    "report_only": true
  },
  "odd_game_interruption": {
    "detail": {
      "blocked_odd_or_incomplete": true,
      "reason": "pair sample size 1999 != frozen budget 2000 (no statistical early stopping; fixed budget only)"
    },
    "no_decision_guard": true
  }
}
```

## stress_definition

```json
{
  "candidate_mean_score": 0.5,
  "p_wl_or_lw": 0.6,
  "probs": [
    0.1,
    0.045,
    0.3,
    0.045,
    0.02,
    0.045,
    0.3,
    0.045,
    0.1
  ]
}
```

## oc_gate_pass

```json
false
```

## conditional_scope

```json
"Conclusion conditional on the fixed FEN suite, bridge schedule, and pair/seed allocation."
```
