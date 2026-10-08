# Experiment output lifecycle policy

Status: normative for all future runs. Enforced by `tools/finalize_experiment.py`
(tested by `tests/test_finalize_experiment.py`). Dry-run is the default.

## 1. Principle: summary-first retention

During execution, detailed per-iteration/per-batch logs are written **only** under
that experiment's isolated temporary run directory. Raw retention is the
exception, not the default.

At every declared checkpoint - **before** any cleanup - the run must generate:

- charts (or their reproducible inputs), and
- a compact aggregate table.

Default diagnostic output is **one multi-line comparison chart per metric family**
(all arms/models overlaid by iteration), never one PNG per epoch/iteration. The
required families are:

- `policy_ce` - policy cross-entropy by iteration
- `value` - value loss, value accuracy, Brier/error, WDL calibration
- `topk_overlap` - policy top-1 and top-5 move accuracy
- `entropy_support` - policy/target entropy, legal-policy mass, support size
- `replay_composition` - replay/source composition, unique-state count
- `search_mcts` - MCTS reads, NN evaluations, cache/TT hit rate, inference time
- `train_val` - train/validation gap, parameter/update norm

The durable summary must cover: iteration, arm, checkpoint hash, train/validation
loss summaries, value/policy metrics, means, medians, quantiles where useful,
categorical modes, sample counts, source/replay composition, unique-state counts,
target entropy/support, timing summaries, gradient-health counts, and warnings.

**MCTS tree images are sparse, selected-position diagnostics only** (initial FEN,
known difficult book positions, decision-critical positions, representative
endgames) - one tree per selected checkpoint and position, never per batch/epoch.
Each plot must carry model/checkpoint hash, iteration, FEN hash, reads, seed, and
configuration hash.

## 1a. Compact per-run output layout

```text
experiments/<run>/
├── REPORT.md            # mandatory durable report
├── metrics.csv          # mandatory compact aggregate, one row per iteration
├── summary.json         # mandatory machine-readable summary
├── manifest.json        # durable run/config/code/seed identity
├── plots/               # one chart per metric family (+ sparse MCTS trees)
├── checkpoints/         # selected/evaluated weights only
└── lifecycle.json       # spec consumed by tools/finalize_experiment.py
```

## 2. What is retained permanently

- final / anchor / evaluated model weights
- the experiment manifest
- configuration and code hashes, seed/environment
- endpoint results
- plots or reproducible chart inputs
- a clear report of what was discarded

## 3. Verification gate (fail closed)

Every chart and summary must be regenerable **once** from the temporary logs, and
the regenerated summary values must match the source records. `FINALIZED.json` is
written **only** after this passes. If any regeneration check is missing or
mismatches, finalization does not happen and **nothing is deleted**.

## 4. Cleanup (only after finalization)

After finalization, delete temporary per-iteration/per-batch logs, raw debug
traces, duplicate charts, caches, and disposable replay shards **according to an
exact manifest** (`DISCARDED_FILES.csv`). Cleanup refuses to run unless:

- `FINALIZED.json` exists,
- the discarded-file manifest exists,
- and verification passed.

Cleanup is **junction-aware** (never traverses or removes a junction as if it
were a directory), **hardlink-aware** (deleting one name of an N-link file frees
nothing), **idempotent**, and **never uses a recursive delete that follows
junctions**. The report, `metrics.csv`, `summary.json`, `manifest.json`,
selected weights, `final_verification_record.json`, the spec, and the manifests
are always protected and are never deleted by cleanup. Cleanup also writes
`NO_LONGER_RECOMPUTABLE.md` stating exactly which analyses can no longer be
recomputed from the retained data.

## 5. Raw retention is a per-experiment exception

Raw records are kept only when required by a **pre-declared** scientific claim
(paired-game statistics, per-position bootstrap evidence, gradient-failure
investigation, or an active/resumable run). The exception must be declared in the
experiment manifest with a **reason** and an **expiry**. Otherwise the report must
state that the claim is **no longer exactly recomputable** after cleanup.

## 6. Protected regardless of policy

Keep active production data, frozen evaluation suites, quarantine artifacts,
resumable runs, evaluated checkpoints, and records required for a pre-registered
statistical test protected until separately reviewed.

## 7. Command contract

```
python -m tools.finalize_experiment scan     --run <path> --out <dir>
python -m tools.finalize_experiment finalize --run <path> --verify            # dry-run
python -m tools.finalize_experiment finalize --run <path> --verify --apply    # writes FINALIZED.json
python -m tools.finalize_experiment finalize --run <path> --verify --cleanup --apply
```

- Dry-run default: nothing is deleted or marked final without `--apply`.
- `finalize` requires a `lifecycle.json` spec at the run root declaring
  `durable_artifacts`, `mandatory_files` (`metrics.csv`, `summary.json`,
  `REPORT.md`), `chart_families`, `selected_checkpoints`, `required_globs`,
  `keep_globs`, and `regeneration_checks` (each check:
  `{artifact, generator, sha256}`). Missing checks or families => fail closed.
- `finalize --verify --apply` writes `DISCARDED_FILES.csv` (the exact deletion
  manifest) and only then, if verification passed, `FINALIZED.json`.
- Junctions are reported, never traversed. Hardlink reclamation uses exact
  `file_id`/`n_links` (last-link-wins).
- Exit codes: `0` ok, `2` verify failed, `3` cleanup refused.

## 8. Do not use removable/FAT32 media

The FAT32 USB (`D:`) must never be used as a temporary workspace for this system
(removable, 4 GB file cap, no NTFS link semantics).

## 9. Manual deletion vs. finalization (`externally_deleted`)

A bundle removed by hand (not by `tools/finalize_experiment.py`) must be
registered as **`externally_deleted`** in
`protocols/externally_deleted_bundles.md` (machine-readable:
`diagnostics/runs/externally_deleted_bundles.json`).

Rules:

- `externally_deleted` bundles **cannot receive `FINALIZED` retroactively**.
- Absence of a bundle is **not** proof of safe finalization; a pre-deletion
  manifest (e.g. a corrected manifest) is **not** proof of current existence.
- Do not restore, recreate, or finalize a missing bundle; do not use recovery
  tools.
- Record for each: deletion time (if available), surviving reports/manifests/
  checkpoint paths with hashes, and the scientific claims that are now
  unrecoverable.
- Finalization validation must use a synthetic fixture or a **copied** legacy run,
  never the missing bundles. The tool preserves model weights only when they are
  explicitly declared or verified from a final-checkpoint record; otherwise it
  fails closed.
