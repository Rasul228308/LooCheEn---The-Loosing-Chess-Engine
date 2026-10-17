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
- `resolve_asset_path(rel)` is the read-safe resolver: with no explicit
  `ASSET_ROOT` it returns `rel` unchanged (prior behavior preserved); with an
  explicit `ASSET_ROOT` it resolves under that root and fails loudly when the
  asset is missing. `asset_path(rel)` is the write-safe variant: it resolves
  under the root but does not require the file to exist and never creates a
  directory (used for checkpoint targets that may be written).
- `storage_config_active()` is true only when `ASSET_ROOT` is explicitly set;
  without it every consumer keeps its historical cwd-relative behavior.
- Consumers wired through the resolver: `tools/checkpoint_util.checkpoint_path`
  (checkpoint identity and paths preserved), `tools/benchmark_search_quality`
  (suite open, forensic reference glob, training-shard glob, holdout dir), and
  `evaluation.metrics.load_holdout_rows` (frozen holdout).
- Checkpoint reads and writes have **separate destinations**:
  `tools/checkpoint_util.checkpoint_path(iter)` is the read/resume path (existing
  local file, else an existing supplied weight under ASSET_ROOT, else the local
  write location); `checkpoint_output_path(iter)` is the write path and follows
  the mutable run root when `RUN_ROOT` is configured, else the mutable working
  directory. `pipeline.py` writes the candidate and carry-forward checkpoint via
  `checkpoint_output_path`. As defence in depth,
  `beta_chess.checkpoint.save_model_checkpoint` raises `PermissionError` for any
  path inside a configured ASSET_ROOT, so a new run can never overwrite an
  immutable backup/anchor asset at `F:\backup\workdir-required\BetaChess-main`.
- Explicit input selection: `tools/checkpoint_util.resolve_input_checkpoint(iter,
  path=None, expected_sha256=None)` (or `BETACHESS_INPUT_CHECKPOINT` /
  `BETACHESS_INPUT_CHECKPOINT_SHA256`) is used by `pipeline.py` for the training
  input. When a selection is given it is honored **verbatim**: it must exist
  (`FileNotFoundError` otherwise) and, when an expected hash is supplied, its
  SHA-256 must match (`ValueError` otherwise). An explicit selection never falls
  back to a same-named local file, so a stale C: copy can never silently shadow a
  selected F: asset. Without a selection the default `checkpoint_path(iter)` read
  path is used (unchanged). An expected hash without a selected path is refused.
- Tested: `tests/test_storage_sync.py` (working-directory independence,
  missing root/asset, hash of the frozen suite, both checkpoints load, suite
  has 120 positions, default-vs-configured resolution) and
  `tests/test_storage_integration.py` (real entry points from a different
  working directory against tiny fixtures in a separate configured root;
  missing assets fail without creating replacement directories; checkpoint
  read/write separation; write refusal under ASSET_ROOT; explicit check against
  the real `F:\backup\workdir-required\BetaChess-main` root when present).

Not implemented yet:
- Remaining engine callers (e.g. dataset paths in `config.py`, other pipeline run
  writers, `beta_chess/trainer.py` literal `model_data/...` outputs) are not yet
  rewired; wiring is a later, separately scoped change.
- `run_root`, `scratch_root`, and `research_root` are resolved but no run
  writer consumes them yet.

## Synchronization (`tools/sync_assets.py`)

Implemented:
- Explicit CLI only; **dry run by default**. `--apply` performs copies.
- Explicit allowlist: each item is `ASSET_ID=SOURCE_PATH` (or a bare path,
  where the basename becomes the ID). Items not in the allowlist are skipped.
- Deny-list enforcement: `.git`/`.hg`/`.svn`, `.venv`/`venv`, `__pycache__`,
  `.mypy_cache`, `.pytest_cache`, `.ruff_cache`, `.tox`, `node_modules`, any
  `.tmp`/`.temp`/`.part`/`.incomplete`/`.crdownload` suffix, and junction
  targets return `skip-excluded` and are never copied.
- Completed-file copying: copy to `<dst>.tmp`, verify SHA-256 against source,
  then publish with `os.replace` (same-filesystem rename).
- Hash verification before publish; a mismatch aborts and removes the temp.
- Conflict refusal: an existing destination with a different hash returns
  `conflict-different-hash` and is not overwritten (unless `force=True`).
- Idempotence: re-running yields `already-identical`.
- No deletion propagation: files at the destination are never removed.
- Disconnected/absent destination returns `destination-unavailable:...` rather
  than raising, and never deletes the source.
- One bounded synchronization record per run (`--record`, default
  `<assets>/sync_record.json`; overwritten in place, never appended) with
  counts, per-entry status/size/SHA-256, and a `pending` list of assets not yet
  present and identical at the destination. `--no-record` disables it.
- Tested: `tests/test_storage_sync.py` (dry-run default, conflict, idempotence,
  not-in-allowlist, missing destination, no-deletion, deny-list exclusion,
  record/pending, record overwrite).

Not implemented yet:
- Scheduled invocation and any monitoring platform are out of scope.
- No automatic deletion or scheduled cleanup is enabled anywhere.
- The record is a local bounded artifact; no remote/offsite push is performed.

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
