# Pilot A/B report — top-mover loss multiplier

Status: executed 2026-11-22. Inference/evaluation only; no promotion, no
pointer change, no shard mutation. Decision follows the rule pre-registered in
`docs/NUMERICAL_DECISIONS.md` before any pilot checkpoint existed.

## Erratum (2026-11-23): case-insensitive account mask

The original primary evaluation used an exact-case match against the 50 Lichess
accounts. Lichess usernames are case-insensitive, so the mask matched only 17/50
accounts and covered 238,904 rows. The corrected mask uses `casefold()` on both
sides and covers 699,231 API top-mover rows.

Corrected primary decision CE (same checkpoints, corrected eval mask):

| Quantity | Corrected value |
|---|---|
| Pilot A | 1.590283 |
| Pilot B | 1.590279 |
| Rule result | TIE |
| Decision | keep `top_mover_multiplier=1.0` |

The TIE and the multiplier decision are unchanged. The row counts and CE values
in the tables below are the original exact-case evaluation and are superseded
for the primary API set only; validation and top-stratum tables are unchanged.

Also corrected for future runs: the historical top-stratum mask lived at the
pool root while the loader reads `top_mover_mask.u8` from the shard directory,
so pilot B's x2.0 multiplier did not reach those rows. V2 sidecars are written
beside the shards (`prepared/top_stratum_v2_2025-11_2026-10_casefold/` and the
regular pool shard dirs). The registered TIE/keep-x1.0 outcome stands.

## Outcome

**TIE. Keep `top_mover_multiplier=1.0`.**

| Quantity | Value |
|---|---|
| Primary: API top-mover decision CE, pilot A | 1.559690 |
| Primary: API top-mover decision CE, pilot B | 1.559653 |
| B improvement over A | 0.000037 |
| B spread (60k/65k/70k primary CE) | 0.016765 |
| Win threshold (`CE_A - spread_B`) | 1.542925 |
| Guard: validation decision CE A -> B | 1.504742 -> 1.507039 (+0.002298) |
| Guard limit | +0.010000 (passes, B does regress) |
| Rule result | B gain 0.000037 < spread 0.016765 -> TIE |

No winner is declared beyond this rule.

## Configuration

| Item | Value |
|---|---|
| Base | `model_data/current_net_b8c128_iter235.pth.tar`, sha256 `b20d78c1...a49d88` |
| Architecture | b8c128: 8 residual blocks, 128 conv channels, 16 SE, 32 policy |
| Pool | P1 2026-10 + 2025-11 + top stratum = 9,046,437 rows |
| Shard rows | 3,866,847 + 4,514,965 + 664,625 |
| Steps | 70,000 per pilot; 2 passes; batch 256; seed 235 |
| Optimizer | AdamW, LR 3e-4 constant after 250-step warmup, wd 0.01, clip 1.0, AMP |
| Loss | policy + value; `legal_mass_lambda=1.0`; moves-left weight 0 |
| Probe | 20,000 seeded validation decision rows every 5,000 steps, log-only |
| Checkpoints | milestones at 60,000 / 65,000 / 70,000; final at 70,000 |
| Pilot A | `top_mover_multiplier=1.0` |
| Pilot B | `top_mover_multiplier=2.0` |

Identical seed, sampler, pool order, architecture, and hyperparameters for A
and B. Only the lazy policy-weight multiplier differs.

## Artifacts

| Artifact | Bytes | sha256 |
|---|---|---|
| `pilot_A/model_data/pilotA_iter1.pth.tar` | 11,051,647 | `b2af8d52fbfa...62de66` |
| `pilot_A/.../pilotA_step060000.pth.tar` | 11,052,507 | `2cb948422a3a...924a4e` |
| `pilot_A/.../pilotA_step065000.pth.tar` | 11,052,507 | `93266402b652...7103e5` |
| `pilot_A/.../pilotA_step070000.pth.tar` | 11,052,507 | `b2c1d05f36a6...db8aba` |
| `pilot_B/model_data/pilotB_iter1.pth.tar` | 11,051,647 | `268ac079e6b5...e79af3` |
| `pilot_B/.../pilotB_step060000.pth.tar` | 11,052,507 | `76d6aff8b731...c09bc3` |
| `pilot_B/.../pilotB_step065000.pth.tar` | 11,052,507 | `17315c2749a2...16a2e6` |
| `pilot_B/.../pilotB_step070000.pth.tar` | 11,052,507 | `4905e19411b5...e5ff25` |

Run summaries: `pilot_A/run_summary.json`, `pilot_B/run_summary.json`.
Eval JSON: `diagnostics/logs/pilot_eval_full.json`,
`diagnostics/logs/pilot_eval_B_milestones.json`.

## Integrity

Phase I passed with 0 failures (`diagnostics/logs/phase1_integrity.log`):
checkpoint and shard-manifest hashes registered; all `states.npy` input hashes
match; 7x7 game-ID disjointness all zero; top-mover mask exact; 100,000-row
move-legality sample 0 violations; sampler covers each row once per pass;
same-seed loaders identical for 100 batches; A/B differ only in weights.
Protected trees match baseline for `model_data`, `runs`, `native_core/target`;
`datasets` has +49 approved new files and no pre-existing file changed.
Full pytest at Phase I: 592 passed, 10 skipped, only the 9 known non-D10
failures. Post-pilot re-run with CUDA hidden: 590 passed, 12 skipped, same 9
failures (`diagnostics/logs/phase7_pytest.log`); the two extra skips are the
GPU-dependent tests.

## Training curves

Probe CE (20,000 validation decision rows; base 2.381924):

| Step | Pilot A | Pilot B |
|---|---|---|
| 5,000 | 1.696020 | 1.693833 |
| 10,000 | 1.658970 | 1.655907 |
| 15,000 | 1.634729 | 1.631188 |
| 20,000 | 1.611682 | 1.613894 |
| 25,000 | 1.592404 | 1.590732 |
| 30,000 | 1.581723 | 1.580290 |
| 35,000 | 1.566560 | 1.567935 |
| 40,000 | 1.556787 | 1.558077 |
| 45,000 | 1.543909 | 1.546348 |
| 50,000 | 1.541743 | 1.540469 |
| 55,000 | 1.531737 | 1.535281 |
| 60,000 | 1.525456 | 1.527708 |
| 65,000 | 1.518361 | 1.524699 |
| 70,000 | 1.513630 | 1.516825 |

Final training loss: A 0.801581, B 0.801538. Grad-norm mean: A 0.7899,
B 0.7867. Non-finite grads: 26 in each (AMP skips, no NaN loss). Peak VRAM
260.5 MB. No abort condition fired.

Wall time: A 7,148 s (9.79 steps/s), B 3,580 s (19.55 steps/s). The A run
overlapped host GPU contention; B ran clean. This is not a controlled timing
comparison.

## Evaluation

Decision-only metrics (`legal_count > 1`; top-5 uses `legal_count > 5`).
Rows are the mask-filtered rows shown by the evaluator.

| Set | Checkpoint | Rows | Decision rows | CE | Top-1 | Top-5 |
|---|---|---:|---:|---:|---:|---:|
| validation | iter235 | 680,951 | 473,656 | 2.421461 | 0.360088 | 0.692191 |
| validation | iter3 | 680,951 | 473,656 | 1.558792 | 0.472898 | 0.797183 |
| validation | pilot A | 680,951 | 473,656 | 1.504742 | 0.488549 | 0.815238 |
| validation | pilot B | 680,951 | 473,656 | 1.507039 | 0.488939 | 0.814063 |
| account_validation | iter235 | 410,311 | 283,160 | 2.399697 | 0.363582 | 0.688091 |
| account_validation | iter3 | 410,311 | 283,160 | 1.571819 | 0.473121 | 0.793579 |
| account_validation | pilot A | 410,311 | 283,160 | 1.513012 | 0.490225 | 0.810333 |
| account_validation | pilot B | 410,311 | 283,160 | 1.514899 | 0.489921 | 0.810635 |
| both_heldout | iter235 | 6,121 | 4,140 | 2.677174 | 0.349517 | 0.676798 |
| both_heldout | iter3 | 6,121 | 4,140 | 1.582977 | 0.465942 | 0.796353 |
| both_heldout | pilot A | 6,121 | 4,140 | 1.523753 | 0.486232 | 0.811550 |
| both_heldout | pilot B | 6,121 | 4,140 | 1.523611 | 0.485266 | 0.814590 |
| API top-mover (primary) | iter235 | 238,904 | 179,567 | 2.276331 | 0.360890 | 0.692921 |
| API top-mover (primary) | iter3 | 238,904 | 179,567 | 1.657151 | 0.450951 | 0.777394 |
| API top-mover (primary) | pilot A | 238,904 | 179,567 | 1.559690 | 0.476246 | 0.807222 |
| API top-mover (primary) | pilot B | 238,904 | 179,567 | 1.559653 | 0.476669 | 0.808374 |
| top stratum top-mover | iter235 | 336,569 | 253,439 | 2.294234 | 0.362655 | 0.692435 |
| top stratum top-mover | iter3 | 336,569 | 253,439 | 1.615998 | 0.464853 | 0.785771 |
| top stratum top-mover | pilot A | 336,569 | 253,439 | 1.482735 | 0.499379 | 0.825566 |
| top stratum top-mover | pilot B | 336,569 | 253,439 | 1.484338 | 0.499059 | 0.825934 |

Pilot B milestone primary CE: 60k 1.576417, 65k 1.571793, 70k 1.559653.

## Caveats

- The primary set is the API-gid eval shard, opened eval-only; its top-mover
  mask (238,904 rows) comes from the v2 JSONL `player` field and the 50 top
  accounts. The top-stratum set is training data, not a held-out set.
- D5b sampler-position restore remains deferred. Resume restores model,
  optimizer, scaler, and schedule, but not the exact row position in a pass.
- Milestones and finals are model-only checkpoints plus a resume sidecar; no
  optimizer state is stored at milestones.
- This pilot is a single seed per arm. The registered spread rule is a local
  stability check, not a confidence interval.
- No early stopping, checkpoint selection, promotion, or pointer change was
  performed. The x1.0 arm remains the default.
