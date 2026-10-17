# Recovery workspace task — corrected final report

Status: **partial / bounded pass**. This is not a full verified recovery
workspace and does not include verified synchronization of real assets.

## Plain-language summary
A single centralized storage config (`storage_paths.py`) resolves project/asset/
run/scratch/research roots and resolves assets relative to `ASSET_ROOT`
independently of the working directory, failing loudly when an asset is absent.
An explicit, non-destructive `tools/sync_assets.py` copies allowlisted files
with SHA-256 verification, refuses conflicts, is idempotent, and never deletes.
A small recovery rehearsal rebuilt the code from a recorded local revision,
loaded both protected checkpoints and the 120-position frozen suite **from the
hash-verified F: backup**, and proved that no module or asset came from the
original C: checkout. No remote push, history rewrite, migration, or deletion
was performed. Parallel agents' work was not staged or modified.

## Implemented / tested / blocked / not done

| Item | State | Evidence |
|---|---|---|
| `storage_paths.py` resolver (5 roots, env precedence, cwd-independent) | Implemented + tested | `tests/test_storage_sync.py` (11 passed) |
| `require_asset` fail-safe on missing root/asset (no fallback) | Implemented + tested | `test_missing_root_fails`, `test_missing_asset_fails_without_fallback` |
| Both checkpoints load through resolver | Implemented + tested | `test_checkpoint_and_suite_compatibility` |
| Frozen suite (120 positions) loads through resolver | Implemented + tested | same test + F: read-only check |
| Explicit non-destructive sync (dry-run default, allowlist, hash verify, temp+rename, conflict refusal, idempotent, no deletion) | Implemented + tested | `test_sync_*`, `test_sync_never_deletes` |
| Sync deny-list (`.git`, caches, junctions) enforcement | **Not done** | allowlist only; documented as intended |
| Bounded sync record / pending-asset report | **Not done** | not coded |
| Engine rewiring to `require_asset` | **Not done** | module is additive |
| F: read-only integration with hash-verified assets | Tested | hashes match recorded identities (suite C2AFF29…, iter235 B20D78C…, iter236 ED1A4C6…) |
| Disconnected/missing drive bounded failure | Tested | `destination-unavailable`, `FileNotFoundError` |
| Recovery rehearsal, local revision | Tested | rev `378cbed70b363e58bd9fcc416b9e0e06368468c2`, modules isolated, F: assets |
| Recovery from current `origin/main` | **Not verified** | no push authorized |
| History filtering (Gate C) | **Not done (separate gate)** | blocked by design |
| Pre-commit hooks on task files | Passed | `ruff` hook passed |
| Remote push / C: deletion / history rewrite | Not performed | out of scope |

## Exact changed files (task-owned)
- `BetaChess-main/storage_paths.py` (new)
- `BetaChess-main/tools/sync_assets.py` (new)
- `BetaChess-main/tests/test_storage_sync.py` (new)
- `BetaChess-main/docs/STORAGE_SYNC_SPEC.md` (rewritten: implemented vs intended)
- `BetaChess-main/docs/ASSET_INVENTORY.md` (clarified verified vs not)
- `BetaChess-main/docs/RECOVERY_WORKSPACE_TASK_FINAL.md` (this correction)
- `BetaChess-main/config/storage_paths.py` (deleted — it shadowed the top-level
  `config.py` module and broke `from config import load_config`)

## Recovery rehearsal
- Path: `C:\Users\RASSUL~1\AppData\Local\Temp\rehearse_recovery`
- Size: ~3.4 MB (lean code copy; no model_data/datasets/native target)
- Source revision: `378cbed70b363e58bd9fcc416b9e0e06368468c2` (local)
- Assets: `F:\backup\workdir-required\BetaChess-main` (read-only, hash-verified)
- Result: 11/11 focused tests pass; both checkpoints load; suite = 120 positions;
  all imported modules resolved under the rehearsal dir (none from the original
  checkout). Rehearsal is disposable; delete after review.

## Git / parallel agents
- Parallel work was committed by the other agents (`b4ef8a6`, `b9f3ea2`,
  `378cbed`); this task did not stage, revert, or relocate it.
- No legacy-search files deleted by another agent were restored.

## Free space
- C: ~13.1 GB free; F: (removable NTFS USB) ~101.5 GB free.

## Requires separate approval
- Any remote push (review outgoing commit range, large files, secrets, remote
  movement, non-force suitability).
- Gate C history filtering and any migration/cutover.
- Engine rewiring, deny-list enforcement, sync records, scheduled sync.
