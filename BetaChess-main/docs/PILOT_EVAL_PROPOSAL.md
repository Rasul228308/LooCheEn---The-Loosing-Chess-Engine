# Pilot evaluation proposal (not run)

Status: proposed 2026-11-22. No eval run, no training, no promotion.
Decision-only metrics: legal-masked policy CE, top-1, top-5 on decision rows
(`legal_count > 1`; top-k counts rows with `legal_count > k`). No value or
moves-left claims from this list.

## Checkpoints

| ID | Path | Role |
|---|---|---|
| iter235 | `model_data/current_net_b8c128_iter235.pth.tar` | pre-run baseline (read-only, A10) |
| iter3 | `diagnostics/human_only_run/model_data/current_net_b8c128_iter3.pth.tar` | current human-only baseline |
| pilot A | `diagnostics/human_only_run/pilot_A/model_data/..._iter3.pth.tar` | top-mover x1.0 (proposed) |
| pilot B | `diagnostics/human_only_run/pilot_B/model_data/..._iter3.pth.tar` | top-mover x2.0 (proposed) |

## Evaluation sets

| Set | Rows | Source |
|---|---|---|
| validation | 680,951 | `prepared/monthly_p1_2026-10_optionB/validation_shards_u8` |
| account_validation | 410,311 | `prepared/monthly_p1_2026-10_optionB/account_validation_shards_u8` |
| both_heldout | 6,121 | `prepared/monthly_p1_2026-10_optionB/both_heldout_shards_u8` |
| API-gid set | 1,154,254 | `prepared/api_gid_eval_shards_u8` (marker `EVAL_ONLY.json`) |
| top-mover rows only | 336,569 | `prepared/top_stratum_2025-11_2026-10/train_shards_u8` filtered by `top_mover_mask.u8 == 1` |

## Matrix

All 4 checkpoints x all 5 sets, decision-only. Report per-set CE, top-1,
top-5, row counts and the exact filter (`legal_count > 1`). API-gid shards are
opened with `allow_eval_only=True`; the training pool refuses them by marker.

## Rules

- Frozen-row postfilter already removed these keys from the top stratum.
- No checkpoint is moved or overwritten (A10).
- No metric is used for early stopping or checkpoint selection (D2).
- Any number chosen during evaluation goes to `docs/NUMERICAL_DECISIONS.md` as
  proposed before it is used.
