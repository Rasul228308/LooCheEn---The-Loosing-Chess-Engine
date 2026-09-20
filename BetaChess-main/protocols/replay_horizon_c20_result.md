# Replay-horizon AB experiment — c20 result

Status: **DECISION_REVIEW_REQUIRED** (no adoption; production untouched).

## Execution outcome

- Experiment root: `experiments/position_sampling_ab_large_replay_c20_audited`
- Code revision: `c69ec22a837eefe31d54f5bf8cf1fffe844bde81` (runner integration)
- Anchor: `dda0428a2320b2f721fd386c703a124b379c9bd3493c52f5e45def4f30389e49`
- Both arms completed **10 matched transitions** (depths 21–30, global iterations
  256–265); runner state `run_verified`.
- 20 `depth_verified`, 10 `paired_audit_gate_ok`, 1 `run_verified`; **no hard
  failure, no retry, no resume**.
- Wall time: prepared 2026-09-20T17:58:56Z → run_verified 2026-09-20T22:50:33Z
  (~4 h 52 m).

## Integrity and production protection

- `run_replay_horizon_ab.py verify` before and after: **OK** (per-arm configs,
  anchor, inputs, production).
- Production `settings.json` sha256 `ec10c8acc55b921d…` **unchanged**
  (`max_replay_positions=15000`, no `replay_generation_aware` key).
- Production checkpoint pointers and baselines **untouched**; no promotion/adoption.
- Config diff `only_allowed=true`: arms differ only in replay fields.
- Control/candidate overlay + resolved + live settings hashes all match manifests.

## Replay behavior actually observed

Control (legacy): every transition `effective_replay_window=15000`,
`replay_rows_loaded=15000`, stop reason `keep_ratio_zero` — legacy age-weighted
selection, byte-for-byte unchanged.

Candidate (generation-aware): every transition `effective_replay_window=244496`,
exactly **4 generation directories including the newest**, no legacy fallback;
cap never exceeded 250,000.

| iter | candidate generation IDs | replay rows |
|---|---|---|
| 256 | 255,254,253,252 | 243,629 |
| 257 | 256,255,254,253 | 244,088 |
| 258 | 257,256,255,254 | 244,496 |
| 259 | 258,257,256,255 | 244,496 |
| 260 | 259,258,257,256 | 244,496 |
| 261 | 260,259,258,257 | 244,496 |
| 262 | 261,260,259,258 | 244,496 |
| 263 | 262,261,260,259 | 244,496 |
| 264 | 263,262,261,260 | 244,160 |
| 265 | 264,263,262,261 | 244,239 |

## Primary endpoint (pre-registered)

Paired full-corpus labeled-book value, paired per FEN, 10,000 resamples, seed 7,
n=3026 eligible labeled positions, identical FEN set:

| comparison | mean Δ (candidate − control) | 95% CI | reading |
|---|---|---|---|
| overall value | **−0.0588** | [−0.0810, −0.0373] | resolved, **control better** |
| won class | +0.0018 | [−0.0287, +0.0311] | inconclusive |
| lost class | **−0.1337** | [−0.1647, −0.1027] | resolved, **control better** |

Value accuracy: candidate 0.7680 vs control 0.8268.

## Won/lost stratification

Won class is neutral (CI includes 0); lost class shows a large, resolved effect in
favor of the control (legacy replay). There is **no class tradeoff in the
candidate's favor** — the candidate is worse overall and specifically worse on
the lost class.

## Secondary evidence

- Book winning-policy top-5: candidate 0.5340 vs control 0.6845 — a substantial
  regression, consistent with the value-side and class results.
- Frozen search-quality suite, holdout policy/value calibration, and explicit
  replay-age distribution tables were **not produced** for this endpoint and are
  marked unavailable rather than estimated.

## Resource cost

- Candidate replay add-on (preflight): ≈983 MB ColumnarData, ~3.0 s load +
  ~2.8 s dedup per iteration; cap ≤244,496 rows (ceiling 250,000).
- Full run ≈4 h 52 m for 20 transitions.

## Limitations

- The inherited c20 `solved_val` input tree carries a preserved metadata/mtime
  verification warning; historical content identity is unresolved. This
  experiment did not modify those inputs; conclusions are conditional on the
  recorded c20 lineage and manifest evidence.
- The pre-registered endpoint command was executed via the arm-aware
  `run_replay_horizon_ab.py eval` because `run_positions_ab.py eval` is hardcoded
  to the sampling arm names (`control_all_positions`/`sample40_evenly_spaced`).
  The frozen book corpus, paired-FEN method, resamples, and seed are unchanged.
- Result is specific to this fixed all-position c20 recipe and this endpoint; it
  is not evidence that larger replay is universally worse.

## Decision recommendation

**CONTROL_RETAINED / candidate not supported.** The primary endpoint resolves in
favor of the legacy 15,000-row replay, the lost class is worse for the candidate,
and the book policy top-5 regresses. No production change is recommended.

## Explicit next decision required

No automatic adoption. Any change to production replay settings from the legacy
15,000-row policy requires a separate, explicit user approval and a dedicated
decision-review report. Both arms, manifests, checkpoints, diagnostics, and
reports are preserved.
