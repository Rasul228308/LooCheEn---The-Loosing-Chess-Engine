# Phase-3 Confirmation Protocol (position sampling) — FROZEN

> Tracked pre-registration. `abfull` did NOT use this rule; it is retrospective_descriptive.
> Phase 3 (training/final match) remains BLOCKED until this file + the Phase-2.5 commit are reviewed.

## Protocol

```json
{
  "evaluation_temperature": 0.5,
  "maximum_complete_pairs": 2000,
  "maximum_games": 4000,
  "name": "opening_bridge_paired_v1",
  "post_bridge_selection": "deterministic_argmax",
  "reads": 200,
  "temperature_plies": 8
}
```

## Hypotheses

```json
{
  "H0_advantage_elo": -10.0,
  "H1_advantage_elo": 0.0,
  "alpha_one_sided": 0.05,
  "beta": 0.1
}
```

## Budget

```json
{
  "assertion": "max_games == 2*max_pairs (enforced)",
  "max_games": 4000,
  "max_pairs": 2000
}
```

## Model

```json
{
  "S1_disambiguation": "true_color_splits = WL,LW ; double_draw = DD (never collapsed)",
  "high_split_rate": "P(WL or LW), DD excluded",
  "mu_delta": "1/(1+10^(-delta/400))",
  "nine_cells": [
    [
      "W",
      "W"
    ],
    [
      "W",
      "D"
    ],
    [
      "W",
      "L"
    ],
    [
      "D",
      "W"
    ],
    [
      "D",
      "D"
    ],
    [
      "D",
      "L"
    ],
    [
      "L",
      "W"
    ],
    [
      "L",
      "D"
    ],
    [
      "L",
      "L"
    ]
  ],
  "pair_likelihood": "P(X=a,Y=b)=(1-rho)p_a p_b + rho p_a I[a=b] (agreement-mixture weight rho in [0,1])",
  "primary_llr": "five-category complete-pair full-game-score LLR (split pairs retained)",
  "single_game": "W=mu-d/2, D=d, L=1-mu-d/2"
}
```

## Inclusion

```json
{
  "complete_pairs_retained": 1300,
  "excluded_weak_records": 12,
  "inclusion_rules": [
    "same-checkpoint self-play OR prequalified near-equal (inconclusive AND |rate-0.5|<=0.05)",
    "protocol-matched to opening_bridge_paired_v1 (reads 200, tau 0.5 first 8 plies)",
    "complete color-swapped pairs; known hashes",
    "every *_vs_iter0* / *_known_weak* / *_seed* record excluded (weak-vs-strong must never calibrate)"
  ],
  "records_retained": 8,
  "records_total": 24,
  "source_file": "shadow_sprt_validation.jsonl",
  "source_sha256": "77d229b9718bd6068459b41a69b1f6c00a7d123ad5fe1184cba30980ca26931b"
}
```

## Calibration

```json
{
  "bootstrap_ci_95": {
    "d_high": 0.5030318602261048,
    "d_low": 0.4491778006166495,
    "rho_high": 0.00015416238437821232,
    "rho_low": 0.0
  },
  "bootstrap_ci_replicates": 2000,
  "color_balance_review_threshold": 0.05,
  "color_balance_white_minus_black": -0.009230769230769232,
  "d_hat": 0.47692308809855877,
  "envelope": {
    "clipping": [],
    "d_max": 0.6269230880985588,
    "d_min": 0.32692308809855875,
    "rho_max": 0.2,
    "rho_min": 0.0
  },
  "estimator": "nine-cell MLE at mu=0.5 over retained pairs",
  "mle_max_ll": -2742.092620250622,
  "observed_nine_cell_counts": [
    0,
    0,
    334,
    0,
    620,
    0,
    346,
    0,
    0
  ],
  "observed_split_lower95": 0.5002912149792504,
  "observed_split_rate": 0.5230769230769231,
  "rho_hat": 0.0
}
```

## Gates

```json
{
  "color_balance_pass": true,
  "color_balance_pass_rule": "|white-black| <= 0.05",
  "gof": {
    "deviance_observed": 2742.3044,
    "p_value": 0.0001,
    "replicates": 10000
  },
  "gof_pass": false,
  "gof_pass_rule": "parametric bootstrap deviance p >= 0.01",
  "representability": {
    "max_representable_split_over_envelope": 0.22651626466739025,
    "max_split_coordinate": [
      0.32692308809855875,
      0.0
    ],
    "pass": false,
    "pass_rule": "observed one-sided 95% lower bound must not exceed the model maximum"
  }
}
```

## Oc

```json
{
  "grid": [
    {
      "d": 0.32692308809855875,
      "rho": 0.0
    },
    {
      "d": 0.32692308809855875,
      "rho": 0.2
    },
    {
      "d": 0.47692308809855877,
      "rho": 0.0
    },
    {
      "d": 0.47692308809855877,
      "rho": 0.2
    },
    {
      "d": 0.6269230880985588,
      "rho": 0.0
    },
    {
      "d": 0.6269230880985588,
      "rho": 0.2
    }
  ],
  "grid_point_count": 6,
  "nominal": {
    "delta_+10_d0.4769_rho0.000": {
      "accept_frac": 0.9967,
      "accept_lo95": 0.9957566638971025,
      "d": 0.47692308809855877,
      "delta_elo": 10.0,
      "inconclusive_frac": 0.0019,
      "inconclusive_hi95": 0.00261629362351706,
      "reject_frac": 0.0014,
      "reject_lo95": 0.000784983092056523,
      "rho": 0.0,
      "wrong_accept_hi95": 0.9976433361028976,
      "wrong_reject_hi95": 0.002015016907943477
    },
    "delta_-10_d0.4769_rho0.000": {
      "accept_frac": 0.0353,
      "accept_lo95": 0.03226463621147556,
      "d": 0.47692308809855877,
      "delta_elo": -10.0,
      "inconclusive_frac": 0.1803,
      "inconclusive_hi95": 0.1866234281419872,
      "reject_frac": 0.7844,
      "reject_lo95": 0.7776357378944144,
      "rho": 0.0,
      "wrong_accept_hi95": 0.03833536378852444,
      "wrong_reject_hi95": 0.7911642621055855
    },
    "delta_-20_d0.4769_rho0.000": {
      "accept_frac": 0.0001,
      "accept_lo95": 0.0,
      "d": 0.47692308809855877,
      "delta_elo": -20.0,
      "inconclusive_frac": 0.0004,
      "inconclusive_hi95": 0.0007289049246644857,
      "reject_frac": 0.9995,
      "reject_lo95": 0.9991322915093197,
      "rho": 0.0,
      "wrong_accept_hi95": 0.0002644771382213955,
      "wrong_reject_hi95": 0.9998677084906804
    },
    "delta_0_d0.4769_rho0.000": {
      "accept_frac": 0.6766,
      "accept_lo95": 0.6689058037150288,
      "d": 0.47692308809855877,
      "delta_elo": 0.0,
      "inconclusive_frac": 0.2387,
      "inconclusive_hi95": 0.24571183004845096,
      "reject_frac": 0.0847,
      "reject_lo95": 0.08012015591615511,
      "rho": 0.0,
      "wrong_accept_hi95": 0.6842941962849711,
      "wrong_reject_hi95": 0.08927984408384489
    }
  },
  "oc_gate_pass": false,
  "pass_failures": [
    "delta_0_d0.3269_rho0.000: P(accept|0) lower95=0.551 < 0.60",
    "delta_0_d0.3269_rho0.000: P(inconclusive|0) upper95=0.376 > 0.35",
    "delta_0_d0.3269_rho0.200: P(accept|0) lower95=0.468 < 0.60",
    "delta_0_d0.3269_rho0.200: P(inconclusive|0) upper95=0.467 > 0.35",
    "delta_0_d0.4769_rho0.200: P(accept|0) lower95=0.597 < 0.60"
  ],
  "replicates_per_cell": 10000,
  "worst_case_over_grid": {
    "accept_lo95": {
      "key": "delta_-20_d0.3269_rho0.000",
      "value": 0.0
    },
    "inconclusive_hi95": {
      "key": "delta_0_d0.3269_rho0.200",
      "value": 0.46679602751499333
    },
    "reject_lo95": {
      "key": "delta_+10_d0.4769_rho0.200",
      "value": 0.0004067660171391214
    },
    "wrong_accept_hi95": {
      "key": "delta_+10_d0.6269_rho0.200",
      "value": 0.9994452361040802
    },
    "wrong_reject_hi95": {
      "key": "delta_-20_d0.6269_rho0.000",
      "value": 1.0
    }
  }
}
```

## Artifacts

```json
[
  "protocols/phase3_confirmation.md",
  "protocols/calibration_inclusion_table.json"
]
```
