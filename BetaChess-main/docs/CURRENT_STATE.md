# CURRENT_STATE

Snapshot date: **2026-10-08**. HEAD: **`de349f20631d7a731ee2d526d746204a9a094041`**
(`docs(protocols): register externally deleted bundles and manual-deletion retention rule`).

Full read-only inventory: `diagnostics/runs/repository_reorganization_2026-10-08/`
(`phase0_inventory.json`, `phase0_inventory.py`, `PHASE0_INVENTORY.md`).

## Working tree

Only three files are dirty, all **pre-existing OQ-3 modifications** that must not be
staged, discarded, or changed:

| file | sha256 (working tree) |
|---|---|
| `beta_chess/data_loader.py` | `5a5b4c04cb30efb13d7f742bd8182396128b25f05d3c6f3cf62692f7f7aab7fa` |
| `beta_chess/replay_contribution.py` | `e3dd43e8becca09f58593988248611afa7ff99393a5b4e22b82423d020af3e48` |
| `beta_chess/trainer.py` | `7d498da83c3a7298e3c85b1de260f92589341684fa6aa954a3bce6630a23c1e4` |

`ruff check .` currently reports exactly one error, the pre-existing unused import
`_normalize_source` in `beta_chess/trainer.py` (an OQ-3 file, intentionally untouched).

## Disk and Git

- Free space on `C:`: **~5.13 GiB**.
- Orphaned Git pack `.idx` (`pack-adfd9541…idx`): **no longer present** (a background
  repack completed and reconciled it). No action taken by this workstream.
- No Git GC, no `.idx` removal, no remote operations.

## Size picture (inner root `BetaChess-main/`)

- **16,591 files, 8.536 GiB allocated** (excluding `.venv`).
- **731 junctions** pruned under the inner top level (experiment arm roots point into
  production `datasets/iter*`, `beta_chess`, …).
- **979 hardlink groups**; ~605 MB shared; **~6.50 GiB reclaimable** if whole sets go.
- Largest areas: `datasets` 4.52 GiB, `experiments` 2.92 GiB, `model_data` 0.48 GiB,
  `native_core` 0.30 GiB, `diagnostics` 0.17 GiB, `.mypy_cache` 0.12 GiB.
- Outer caches: `.venv` 4.49 GiB (32,557 files), `.mypy_cache` 138.8 MiB.

## Layout reality

The repository is **nested**: the Git root is the outer folder `BetaChess-main/`
(contains `.git`, `.github`, `AGENTS.md`, `.opencode`, `diagnostics/`), while all
tracked source lives under `BetaChess-main/BetaChess-main/`. CI lint/test jobs run
from the outer root but the `native` job uses `working-directory: BetaChess-main*`.
This mismatch is a navigation/CI hazard, documented in `docs/REPOSITORY_MAP.md`.

## Status of experiments

See `docs/EXPERIMENT_INDEX.md`. No `active` or `resumable` runs. Four bundles were
**externally deleted** and are registered in
`protocols/externally_deleted_bundles.md` (no reconstruction, no retroactive
`FINALIZED`). Their surviving summaries are partial evidence only.

## Protected (do not move/delete)

Production `datasets/`, `model_data/` (anchors + production checkpoints),
`training_checkpoint.json`, frozen evaluation inputs (`eval_pgns/`,
`experiments/replay_weight_bc_2026-09-27_eval_capsule_2026-10-01/`), quarantine roots
(`experiments/replay_contribution_validation_v3_r1137f6e`, `_v4_d9c9bbf`), the forensic
`experiments/_evidence/`, and the three OQ-3 files.

## Reproduction caveat

A random seed does **not** make a full GPU training run exactly reproducible. Only
compact aggregate records plus selected checkpoints are retained; step-level signals
are temporary by default.
