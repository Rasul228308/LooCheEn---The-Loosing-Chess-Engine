# Repository cleanup decisions

Run: repository concision + replay-horizon workstream. Machine-readable local
inventory: `diagnostics/repository_cleanup_inventory.json` / `.md`.

## Inventory

- Tracked files: 207 — all classified `ACTIVE_SOURCE` (113), `ACTIVE_TEST` (37),
  `ACTIVE_PROTOCOL` (53), `ACTIVE_DOC` (4).
- Local top-level items classified per `docs/repository_retention_policy.md`.

## Deleted (confirmed disposable only)

| item | count | reason |
|---|---|---|
| `__pycache__` / `.pytest_cache` / `.ruff_cache` / `.mypy_cache` directories | 21 top-level removals (93 cache dirs identified) | regenerated Python/tool caches |
| empty directories | 23 | stale empty dirs (mostly Rust `native_core/target/*` build leaf dirs) |

No tracked source, test, protocol, doc, experiment bundle, checkpoint, dataset,
dashboard, manifest, report, log, or forensic artifact was deleted.

## Retained (indexed)

- `experiments/` — REQUIRED_REPRODUCIBILITY_ARTIFACT (absolute-path manifests).
- `model_data/` — REQUIRED_FORENSIC_ARTIFACT (anchors, checkpoints).
- `datasets/` — REQUIRED_REPRODUCIBILITY_ARTIFACT.
- `diagnostics/` — ARCHIVE_ONLY_ARTIFACT (archived dashboards, visuals, reports,
  run packages).
- `logs/`, `runs/`, `eval_pgns/` — ARCHIVE_ONLY_ARTIFACT.
- `test_results/` — ARCHIVE_ONLY_ARTIFACT; referenced by `tests/test_models.py`.
- `training_checkpoint.json` — retained untouched (production pointer).
- `training_checkpoint.json.stage2_backup` — retained and indexed (stale pointer
  backup; small, provenance-relevant).
- `_project_support/` — retained (local support docs).

## Tracked source removals

**None.** The pre-delete rule (empty reference search + tests updated + clean
test + replacement path) was not confidently satisfied for any candidate in this
pass (`bench_data.py`, `run_reads_ramp.py`, `temp_sweep_report.py`,
`ablate_mixtures.py`, root shims) because they are referenced by
`tools/README.md`, tests, or historical reports. Per policy they are retained;
`tools/repo_cleanup_plan.md` records them as future archive candidates.

## Uncertain

None recorded. All inventoried items were classified with a documented reason.
