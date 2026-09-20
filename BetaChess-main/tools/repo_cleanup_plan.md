# Repo cleanup & reshuffling plan (Step 1) — tracked

Scope: layout/navigation tidiness + generated-artifact hygiene. No change to
training settings, data paths, or promotion logic. Adoption/arena decisions stay
blocked per earlier phases. Arena failures are treated as expected under
Antichess color asymmetry and close-model degeneracy (no τ/reads/FEN-only fix is
claimed).

## Current state after Step-1 execution
- Top level is a minimal flat monolith (7 root `.py`), consistent with the
  minimal-repo direction (R2/R5). No new package splits are proposed.
- Generated artifacts previously accumulated at the repo root (229 loss-plot
  PNGs, 206 dashboard/ledger JSONLs, 28 logs, 1 monitor CSV). They have been
  **moved, not deleted**, into `diagnostics/archive/` (gitignored) using typed
  one-click subfolders + a `archive_manifest.json`:

```
diagnostics/
  archive/
    loss_curves/        # loss_vs_epoch_iter*.png (one click if ever needed)
    dashboards_jsonl/   # training_lifecycle, book/search dashboards, perf_* …
    logs/               # block/probe stdout/stderr logs
    monitor_csv/
    archive_manifest.json
```

## Navigation conventions (apply to any future restructuring)
- Folders must hold a **lean, scrollable** set of files; high-cardinality bulk
  types go one level down in a clearly named subfolder ("1 additional click"),
  never sprawled across the parent.
- No orphan folders or gratuitous sub-nesting: each directory exists for one
  clear trait (code / tests / archive-of-X / visuals / reports).
- `tools/README.md` is the categorized script index (core infra, lineage,
  experiment harness, analysis/eval, play/vis shims, superseded) and the single
  place to find any tool. Update it when tools change.
- Paths stay config-driven / local-only; no hardcoded machine paths.

## Generated-output policy
- **Stop new root artifacts.** New plots/reports/logs should target
  `diagnostics/visuals`, `diagnostics/reports`, `logs/`, or `runs/` (bulk types
  in typed subfolders). A config-driven output root (`general.output_root`,
  env `BETACHESS_OUTPUT_ROOT`, default legacy behavior) is deferred to the
  diagnostics-infrastructure step so writers can be moved safely without
  touching training behavior now.
- Anchored, repo-root-scoped `.gitignore` lines were added
  (`/*.png`, `/*.jsonl`, `/*.log`, `/*.err`, `/*.csv`, `/diagnostics/`, `/logs/`,
  `/runs/`, `/eval_pgns/`) — deliberately NOT broad patterns elsewhere, so a
  tracked fixture/report is never hidden.
- Historical artifacts are archived with a manifest; nothing was deleted.

## Dead / transitional script disposition (phased: annotate → archive → delete)
| File | Status | Reason / action |
|---|---|---|
| `bench_data.py` | superseded | loader micro-bench replaced by the columnar path; annotate now, move to `tools/_archive/` in a later commit, delete only with explicit go |
| `run_reads_ramp.py` (reads-ramp path) | transitional | superseded by the reads=300 baseline + per-iteration drivers; temp-sweep mode is historical |
| `temp_sweep_report.py` | transitional | historical temperature-sweep reporting |
| `ablate_mixtures.py` | transitional | offline mixture ablation harness, kept for re-use |
| root shims `play.py` / `benchmark.py` / `activation_analysis.py` | consolidation candidates | verify import graph first; document re-export target, then move body into `tools/` and keep the shim only if used externally |
| `audit_evaluator.py` / `validate_shadow_sprt.py` | keep | evaluator-integrity tooling still referenced |

Pre-delete rule (AGENTS): run import-graph + plan-reference checks before any
`.py` removal; deletions are separate explicit actions, never part of Step 1.

## Directory responsibilities (future-proofing)
- `tools/` — flat scripts + `README.md` index.
- `diagnostics/visuals` — generated PNG figures (bulk under typed subfolders).
- `diagnostics/reports` — JSON/Markdown summaries.
- `diagnostics/archive` — gitignored historical artifacts + manifest.
- `protocols/` — tracked frozen experiment/evaluation protocols and results.
- `experiments/` (gitignored) — run roots for the A/B harness.
- `logs/`, `runs/`, `eval_pgns/` — runtime output (gitignored).

## Gates / acceptance for Step 1
- Root has no generated `.png/.jsonl/.log/.err/.csv` clutter (verified: 0/0/0).
- `.gitignore` additions are anchored to the repo root only.
- `tools/README.md` and this plan are tracked; local `_project_support` docs
  refreshed for continuity.
- `pytest tests/` failure fingerprint unchanged (code untouched).
- No training/data/promotion/logic changes.

## Step 2 (repository concision + replay-horizon workstream)

A later pass built a machine-readable inventory
(`diagnostics/repository_cleanup_inventory.json`) and confirmed disposable
cleanup (Python/tool caches, empty dirs only). Current retention policy:
`docs/repository_retention_policy.md`; executed decisions:
`docs/repository_cleanup_decisions.md`. Experiment/log/test-result bundles are
retained in place (absolute-path manifests/reports) and indexed. No tracked
source was removed; the dead/transitional candidates above remain archived-only
candidates pending the pre-delete rule.
