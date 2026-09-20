# Repository retention policy

Purpose: keep the repository concise without erasing research history or breaking
reproducibility. This policy governs both tracked source and local (gitignored)
artifacts.

## Principles

1. **Provenance first.** A file that may support reproducibility, provenance, or a
   completed result is archived or retained in place, never deleted.
2. **Tracked vs local.** Tracked source/tests/protocols/docs are cleaned only via
   explicit, reference-checked removals. Local generated artifacts are governed by
   the retention matrix below.
3. **Classify before acting.** Every candidate is classified before any deletion.
4. **Fail closed.** If a candidate cannot be classified confidently, it is
   retained and recorded as UNKNOWN.
5. **Superseded ≠ disposable.** Superseded, blocked, and failed experiment
   evidence stays indexed.

## Classification vocabulary

- `ACTIVE_SOURCE`, `ACTIVE_TEST`, `ACTIVE_PROTOCOL`, `ACTIVE_DOC`
- `REQUIRED_FORENSIC_ARTIFACT`
- `REQUIRED_REPRODUCIBILITY_ARTIFACT`
- `ARCHIVE_ONLY_ARTIFACT`
- `DISPOSABLE_GENERATED_ARTIFACT`
- `DEAD_TRACKED_SOURCE_CANDIDATE`
- `UNKNOWN`

## Retention matrix (local/gitignored)

| path | classification | decision |
|---|---|---|
| `experiments/` | REQUIRED_REPRODUCIBILITY_ARTIFACT | retain in place |
| `model_data/` | REQUIRED_FORENSIC_ARTIFACT | retain in place |
| `datasets/` | REQUIRED_REPRODUCIBILITY_ARTIFACT | retain in place |
| `diagnostics/` | ARCHIVE_ONLY_ARTIFACT | retain; indexed |
| `logs/` | ARCHIVE_ONLY_ARTIFACT | retain; referenced by tools |
| `test_results/` | ARCHIVE_ONLY_ARTIFACT | retain; referenced by tests |
| `runs/`, `eval_pgns/` | ARCHIVE_ONLY_ARTIFACT | retain |
| `training_checkpoint.json` | REQUIRED_REPRODUCIBILITY_ARTIFACT | retain untouched (production pointer) |
| `training_checkpoint.json.stage2_backup` | ARCHIVE_ONLY_ARTIFACT | retain; indexed |
| `__pycache__`, `.pytest_cache`, `.ruff_cache`, `.mypy_cache` | DISPOSABLE_GENERATED_ARTIFACT | delete |

## Why experiment bundles are retained in place

Experiment manifests, arm manifests, extension manifests, and result reports embed
absolute paths to checkpoints and datasets. Moving a bundle would invalidate those
paths and break provenance, so bundles are **retained in place** and indexed rather
than moved. This is a documented exception to the "move rather than delete" rule.

## Tracked-source cleanup rule

A tracked source file may be removed only if all hold:

1. the import/reference search is empty (code, tests, docs, manifests, README, Git
   history reviewed);
2. relevant tests are updated;
3. a clean-environment test passes;
4. a replacement path exists where necessary.

If any condition is uncertain, the file is retained. No broad package restructure
is performed, and legacy MCTS fallback, historical evaluator code, and import
compatibility shims are retained unless a dedicated rollback plan proves them
unused.
