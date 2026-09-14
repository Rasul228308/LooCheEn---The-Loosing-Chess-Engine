# Sample40 monitored continuation — tracked conclusion

Status: **mixed / inconclusive on learning; PASS on engineering.**
Final checkpoint iter301: **preserved, NOT promoted.** Sample40 remains a
**provisional experimental recipe**, not a production default.
No direct arena-strength claim is made.

## Iteration numbering (exact)

- Training input iterations: **241 through 300**.
- Output checkpoints: **iter242 through iter301**.
- Continuation depths: **c1 through c60**.
- Final output checkpoint: **iter301**.

## Provenance

| item | value |
|---|---|
| seed checkpoint | `current_net_b8c128_iter241.pth.tar` |
| seed sha256 | `d7bdf8caedfa312d8381a563de6034d652c1c13109bd2343dce6d81ff655dbb8` |
| final checkpoint | `current_net_b8c128_iter301.pth.tar` |
| final sha256 / sha1 | `534964c7fcd5f31a25f2c433da92a84ca0c42c36e335f78e8b590ac784aa307a` / `ccc248738aa879a21c627f67ea574a0919c09949` |
| settings sha256 | `ec10c8acc55b921dcf338b82ddcc955eb171615271279de547e3e2672442afbf` |
| frozen search-quality suite hash | `09b12c149326ce7c` (reference `d1bd3e4e1c338878461a18338486e5b0eec83b82`) |
| book corpus sha256 | `b83d1366560fe71c45ba4fc027520b6dcbbf2070648905b3e3532c5b3909f7c2` (row tag `bcee36556eed4fb5`) |
| full-corpus sample | 3,363 positions (labeled eligible 3,026; unproven 337) |

Local artifact roots (not versioned): `experiments/sample40_continuation_monitor60/`
and `diagnostics/runs/sample40_continuation_monitor60/`.

## Engineering verdict: PASS

- 60 verified training depths; checkpoint lineage advanced.
- Isolated experiment root; production state, pointers, settings, and frozen
  inputs verified unchanged; no automatic promotion.
- Disposable smoke run isolated, verified, cleaned; smoke record retained.
- CPU book scoring **exact reproducible** (fresh-process byte-identical canonical
  per-FEN output); GPU scoring **stable within preregistered tolerance**;
  CPU/GPU cross-device **0 non-near-tie top-1 disagreements**.
- Safety gate (book + search-quality only; holdout advisory) did **not** fire.

The non-firing of the safety gate means only: the run did not cross the
deliberately high threshold for severe, persistent, multi-family deterioration.
It is **not** evidence of improvement.

## Learning verdict: mixed / inconclusive

Full-corpus (3,363) descriptive book results:

| checkpoint | value accuracy | win top-1 | win top-5 |
|---|---:|---:|---:|
| sample40 seed iter241 | 0.8192 | 0.3447 | 0.6921 |
| archived all-position control iter241 | 0.7958 | 0.3405 | 0.6727 |
| sample40 final iter301 | 0.8126 | 0.3426 | 0.6949 |

Paired per-FEN bootstrap (eligible n=3,026; 10,000 resamples; seed 7):

| comparison | point estimate | 95% CI | reading |
|---|---:|---|---|
| final iter301 − sample40 seed iter241 | −0.0066 | [−0.0274, +0.0142] | inconclusive; point slightly unfavorable |
| final iter301 − archived all-position control iter241 | +0.0169 | [−0.0033, +0.0367] | inconclusive; point favorable; control is static/contextual only |

**Resolved class tradeoff (the dominant finding):**

| true book class | seed iter241 | final iter301 | change |
|---|---:|---:|---:|
| won positions | 0.8248 | 0.7153 | **−0.1095** |
| lost positions | 0.8124 | 0.9328 | **+0.1204** |

Both shifts are confidence-interval-resolved. The near-neutral aggregate
therefore conceals a material value-head behavioral redistribution. Win-move
top-1/top-5 changes were not resolved; policy evidence does not show the
value-class redistribution translated into better winning-move selection.

The final c60 block mean (0.83248 vs 0.8245 seed telemetry) was a 10-iteration
mean over 1,500-position telemetry rows and is **not** equivalent to the
full-corpus seed-vs-final comparison above.

## Gradient-norm issue (mechanism demonstrated; historical equivalence not proven)

The isolated P3B reproduction (3 depths, same recipe, `BETACHESS_GRADIENT_AUDIT=1`,
throwaway root) demonstrated an **expected AMP/GradScaler containment mechanism**:
2 of 1,026 optimizer attempts had non-finite gradients; GradScaler halved the loss
scale and **skipped** both steps; post-step parameters stayed finite. The recorded
non-finite `grad_norm_mean`/`max` are the pre-clip norms of such skipped overflow
steps, which can produce non-finite norms without parameter instability.

This makes the historical 38/60 records **plausibly benign/contained**, but the short
reproduction does **not** prove every historical non-finite iteration had the same
cause (rates differ: 38/60 iterations vs 2/1,026 attempts). Enable the audit during
the next real matched experiment to correlate per-iteration recorded `grad_norm`
state with non-finite attempts, GradScaler scale reductions, actual skipped steps,
and post-step parameter finiteness. Practical conclusion unchanged: **do not** add a
naive stop gate on recorded `grad_norm_*`; any gate must key on a non-finite gradient
that actually reached the optimizer. Details: `protocols/p3b_gradient_reproduction.md`.

## Required conclusion statements

- sample40 continuation: operationally healthy; evaluator-reproducible;
  not catastrophically deteriorated.
- Overall full-corpus learning benefit: **inconclusive** vs both the sample40
  seed and the archived all-position control.
- No resolved long-horizon causal improvement over all-position training (the
  control was not trained alongside sample40 for 60 iterations).
- Iter301: **preserve, do not promote**. Sample40 production adoption: **not yet**.
- Next training action: matched sample40-vs-all-position control is now eligible
  (P3B resolved); it remains gated behind explicit approval and the observed
  sampling ledger + gradient audit should be enabled for it.

## Evidence locations

- P3A comparison + class bootstrap: `experiments/sample40_continuation_monitor60/analysis_review/01_book_comparison/`
- P3A regeneration verifier: `tools/verify_p3a_regeneration.py`
- Diagnostics: `diagnostics/runs/sample40_continuation_monitor60/` (see `diagnostics/runs/INDEX.md`)
- Corrected (additive) c60 report: `experiments/sample40_continuation_monitor60/reports/c60/decision_report_corrected.md`
