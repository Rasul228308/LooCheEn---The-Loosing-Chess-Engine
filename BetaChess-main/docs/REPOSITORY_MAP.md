# REPOSITORY_MAP

Navigation map for the **nested** BetaChess repository. No code has been moved; this
document explains the current layout and the *target conceptual* layout.

## Actual layout

Git root = the **outer** folder. Tracked source = the **inner** folder.

```text
BetaChess-main/                      # OUTER = Git root
├── .git/                            # repository (do not GC/repack)
├── .github/workflows/ci.yml         # CI (see path hazard below)
├── .opencode/  .agent/              # agent tooling / state (local)
├── .venv/                           # local venv (4.49 GiB, gitignored)
├── .mypy_cache/ .pytest_cache/ .ruff_cache/ .trunk/   # local caches (gitignored)
├── AGENTS.md  opencode.json  LICENSE  .editorconfig  .gitignore  .pre-commit-config.yaml
├── diagnostics/                     # OUTER diagnostics (local)
└── BetaChess-main/                  # INNER = tracked source root
    ├── beta_chess/                  # engine + training implementation  (26 files)
    ├── data_generation/             # data generation package
    ├── search/                      # MCTS search package
    ├── evaluation/                  # evaluation + promotion
    ├── native_core/                 # Rust/PyO3 MCTS (build outputs ~0.30 GiB)
    ├── tools/                       # maintained CLIs (incl. finalize_experiment.py)
    ├── tests/                       # pytest suite (testpaths=["tests"])
    ├── protocols/                   # design/retention protocols (39 files)
    ├── docs/                        # these navigation docs + agent docs
    ├── datasets/                    # PROTECTED inputs (4.52 GiB)
    ├── model_data/                  # PROTECTED weights/anchors (0.48 GiB)
    ├── eval_pgns/                   # frozen evaluation PGNs
    ├── experiments/                 # run bundles (731 junctions)
    ├── diagnostics/                 # reports/runs (local, indexed)
    ├── runs/  logs/  test_results/  # local artifacts
    ├── _project_support/            # local support docs
    ├── config.py  encoding.py  resources.py  pipeline.py  play.py  benchmark.py ...
    ├── settings.json                # production settings (PROTECTED)
    └── training_checkpoint.json     # production pointer (PROTECTED)
```

## Target conceptual layout (not yet applied)

```text
BetaChess-main/
├── beta_chess/   { model, search, encoding, data, training, diagnostics }
├── tools/  tests/  native_core/  configs/
├── docs/         { CURRENT_STATE, REPOSITORY_MAP, EXPERIMENT_INDEX, RETENTION_POLICY, reports/ }
├── experiments/  { active, finalized, protected, externally_deleted }
├── datasets/  model_data/  logs/  settings.json  training_checkpoint.json
```

## Why the engine tree is NOT moved yet

Moving `beta_chess/`, `search/`, `evaluation/`, `data_generation/`, `native_core/`
into subpackages is **unsafe at present** and saves almost no disk:

- **Imports:** `from beta_chess …` (51 files), `from tools …` (47), package imports
  into `search`/`evaluation`/`data_generation`/`native_core` (53), and top-level
  module imports `config`/`encoding`/`resources`/`pipeline` (59). All assume the
  **inner root** on `sys.path`; 49 files manipulate `sys.path` directly.
- **Absolute paths:** **169** tracked/kept files embed `C:\…\BetaChess-main\…`
  paths (experiment/diagnostics manifests). Moving any of those trees invalidates
  provenance.
- **CI:** lint/test run from the outer root; the `native` job uses
  `working-directory: BetaChess-main/native_core` and `BetaChess-main`. A move
  changes CI semantics and needs a reviewed patch.
- **Disk:** engine + docs + protocols are ~1.4 MiB total; relocation saves nothing.

Per `docs/RETENTION_POLICY.md`, bundles and directories that embed absolute paths are
**retained in place and indexed**, not moved.

## Where to look

| I want… | Go to |
|---|---|
| engine/training code | `beta_chess/` |
| CLI tools | `tools/` (index: `tools/README.md`) |
| lifecycle/finalization | `tools/finalize_experiment.py`, `protocols/experiment_output_lifecycle.md` |
| experiment status | `docs/EXPERIMENT_INDEX.md` |
| what was deleted | `protocols/externally_deleted_bundles.md` |
| retention rules | `docs/RETENTION_POLICY.md` |
| current facts | `docs/CURRENT_STATE.md` |
