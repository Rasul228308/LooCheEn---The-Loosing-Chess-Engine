# Phase-2.7 Evaluator-Discrimination Study — results

> Archival evaluation only (no training, no production/pointer/baseline change;
> max_positions_per_game stays 0). Any passing protocol below is NOT authorization
> to run Phase 3.

## suite_fen_count

```json
60
```

## relations

```json
{
  "moderate": {
    "baseline": "current_net_b8c128_iter236.pth.tar",
    "candidate": "current_net_b8c128_iter225.pth.tar"
  },
  "near": {
    "baseline": "current_net_b8c128_iter236.pth.tar",
    "candidate": "current_net_b8c128_iter235.pth.tar"
  },
  "same": {
    "baseline": "current_net_b8c128_iter236.pth.tar",
    "candidate": "current_net_b8c128_iter236.pth.tar"
  },
  "weak": {
    "baseline": "current_net_b8c128_iter236.pth.tar",
    "candidate": "current_net_b8c128_iter0.pth.tar"
  }
}
```

## protocols_tested

```json
[
  "A",
  "B",
  "C",
  "D"
]
```

## schedule

```json
{
  "pairs_per_fen": 1,
  "pairs_per_relation_per_protocol": 120,
  "seeds": [
    1001,
    1002
  ]
}
```

## matrix

```json
{
  "A": {
    "moderate": {
      "fails": [
        "moderate: |white-black| 0.1917 > 0.05"
      ],
      "pass": false
    },
    "near": {
      "fails": [
        "near: |white-black| 0.2917 > 0.05"
      ],
      "pass": false
    },
    "same": {
      "fails": [
        "same: pair-score sd 0.0000 < 0.02",
        "same: P(S=1.0) 1.0000 > 0.9",
        "same: |white-black| 0.2167 > 0.05"
      ],
      "pass": false
    },
    "weak": {
      "fails": [
        "weak: |white-black| 0.2000 > 0.05",
        "weak: weak separation mean_y 0.4167 not behind by 0.1"
      ],
      "pass": false
    }
  },
  "B": {
    "moderate": {
      "fails": [
        "moderate: |white-black| 0.2167 > 0.05"
      ],
      "pass": false
    },
    "near": {
      "fails": [
        "near: |white-black| 0.2167 > 0.05"
      ],
      "pass": false
    },
    "same": {
      "fails": [
        "same: |white-black| 0.2000 > 0.05"
      ],
      "pass": false
    },
    "weak": {
      "fails": [
        "weak: |white-black| 0.3417 > 0.05"
      ],
      "pass": false
    }
  },
  "C": {
    "moderate": {
      "fails": [
        "moderate: |white-black| 0.2917 > 0.05"
      ],
      "pass": false
    },
    "near": {
      "fails": [
        "near: |white-black| 0.2750 > 0.05"
      ],
      "pass": false
    },
    "same": {
      "fails": [
        "same: |white-black| 0.2833 > 0.05"
      ],
      "pass": false
    },
    "weak": {
      "fails": [
        "weak: |white-black| 0.3000 > 0.05",
        "weak: weak separation mean_y 0.4292 not behind by 0.1"
      ],
      "pass": false
    }
  },
  "D": {
    "near": {
      "fails": [
        "near: |white-black| 0.3333 > 0.05"
      ],
      "pass": false
    },
    "weak": {
      "fails": [
        "weak: |white-black| 0.2917 > 0.05"
      ],
      "pass": false
    }
  }
}
```

## any_protocol_passes_full_relevant_matrix

```json
false
```

## d

```json
{
  "construction_fens": 120,
  "frozen_topk": 12,
  "note": "selection rule (top-K by weak-mean) frozen on the construction half; validation runs applied it to the disjoint validation half",
  "validation_fens": 120,
  "validation_schedule_fens": [
    "7k/8/8/p1p5/P1P3p1/3R4/4N3/8 w - - 0 30",
    "r1b1k2r/p1p2p1p/p2p2pn/8/8/P1PPP2P/P3PK1P/RNB2B1R w - - 0 12",
    "r1b1k2r/p1pp1ppp/p4q2/8/Pb6/7N/2PP1PPP/RNBQK2R b - - 1 8",
    "rnb1k1nr/p1pp1p1p/8/1p4R1/1Q6/2P1P2P/PP1PP2P/RNB1KB2 w - - 0 9",
    "rnb1kbnr/1pqpp1pp/5p2/8/1p6/2P3P1/PP1PPP1P/R1BQKB1R b - - 0 8",
    "r1b1kb1r/p1pp1ppp/p4q2/8/P7/8/1PPP1PPP/RNBQK1NR w - - 0 7",
    "1nb1kbnr/rppp1ppp/8/8/8/2P1P1PN/PP1PP2P/RNB1qBR1 b - - 0 7",
    "rnb1k1nr/pppp1ppp/8/8/8/b1P1P2P/PP1PP2P/RNBQKB1R w - - 1 7",
    "rnbqkbnr/1p1pp1pp/5p2/p7/1p3N2/6P1/PPPPPP1P/R1BQKB1R w - - 0 6",
    "Bn2k3/2pp1p1r/7n/p7/P7/2P1P2P/P2PP2P/R1B1K3 b - - 0 15",
    "rnb1kbnr/pppQ1ppp/8/8/8/2P1P2N/PP1PP1PP/RNB1qBR1 b - - 0 6",
    "8/4kp2/8/p1p5/P1P5/8/1N6/4K1k1 b - - 1 27"
  ]
}
```

## fallback_confirmation_basis

```json
"paired labeled-book bootstrap over identical ordered FENs + frozen search-quality benchmark + holdout/policy-value diagnostics + diversity integrity"
```
