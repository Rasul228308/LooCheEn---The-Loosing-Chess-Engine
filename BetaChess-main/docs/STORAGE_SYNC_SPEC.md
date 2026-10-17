# Storage, sync, and recovery — implemented vs intended

This file separates **implemented behavior** (in code, with tests) from
**intentions** that are documented but not yet implemented. Do not claim more
than the "Implemented" sections below.

## Storage paths (`storage_paths.py`, top level of `BetaChess-main/`)

Implemented:
- `get_storage_roots()` resolves five roles: `project_root`, `asset_root`,
  `run_root`, `scratch_root`, `research_root`.
- Precedence per role: environment variable, then default. Defaults preserve
  prior behavior: `project_root` defaults to the current working directory,
  `run_root`/`scratch_root` default under `project_root`, `asset_root` defaults
  to `F:/BetaChess-assets`, `research_root` defaults under `asset_root`.
- `require_asset(rel)` returns an absolute path under `asset_root`, resolves
  independently of the current working directory, and raises
  `FileNotFoundError` when the asset (or root) is absent. It never falls back
  to another root or checkpoint.
- Tested: `tests/test_storage_sync.py` (working-directory independence,
  missing root/asset, hash of the frozen suite, both checkpoints load, suite
  has 120 positions).

Not implemented yet:
- Callers across the engine have **not** been rewired to `require_asset`; the
  module is additive. Wiring is a later, separately scoped change.
- `run_root`, `scratch_root`, and `research_root` are resolved but no run
  writer consumes them yet.

## Synchronization (`tools/sync_assets.py`)

Implemented:
- Explicit CLI only; **dry run by default**. `--apply` performs copies.
- Explicit allowlist: each item is `ASSET_ID=SOURCE_PATH` (or a bare path,
  where the basename becomes the ID). Items not in the allowlist are skipped.
- Completed-file copying: copy to `<dst>.tmp`, verify SHA-256 against source,
  then publish with `os.replace` (same-filesystem rename).
- Hash verification before publish; a mismatch aborts and removes the temp.
- Conflict refusal: an existing destination with a different hash returns
  `conflict-different-hash` and is not overwritten (unless `force=True`).
- Idempotence: re-running yields `already-identical`.
- No deletion propagation: files at the destination are never removed.
- Disconnected/absent destination returns `destination-unavailable:...` rather
  than raising, and never deletes the source.
- Tested: `tests/test_storage_sync.py` (dry-run default, conflict, idempotence,
  not-in-allowlist, missing destination, no-deletion).

Not implemented yet:
- Deny-list exclusion of `.git`, `.venv`, build caches, temp logs, incomplete
  files, and junction targets is **documented intent but not enforced in code**.
  The current guarantee comes from the explicit allowlist, not from filtering.
- A bounded synchronization record and pending-asset reporting are not written.
- Scheduled invocation and any monitoring platform are out of scope.
- No automatic deletion or scheduled cleanup is enabled anywhere.

## Recovery contract

Implemented and verified:
- Recovery of the two protected checkpoints and the 120-position frozen suite
  from an explicitly hash-verified asset root (verified read-only against the
  F: backup copy; hashes match the recorded identities).
- Recovery rehearsal in a disposable directory from a recorded local revision
  (`378cbed70b363e58bd9fcc416b9e0e06368468c2`) with modules isolated from the
  original checkout, reading assets from F:.

Not verified:
- Recovery from the **current `origin/main`**. The rehearsal used a local
  revision; no push is authorized. Remote recovery is verified only after an
  approved push and a fresh clone.
- History filtering remains a separate Gate C decision.
