# REPO_MAP (agent navigation)

Read this map before listing the tree. Search ignores are in the git-root `.ignore`.
Status: ACTIVE = current source/docs; LEGACY = historical; GENERATED = rebuildable
output; DATA = protected inputs; CONCURRENT-DO-NOT-TOUCH = other work in progress.

## Top level

| Path | Purpose | Status | Agents |
|---|---|---|---|
| `AGENTS.md` | Stable agent rules and token protocol | ACTIVE | READ |
| `opencode.json` | OpenCode project config | ACTIVE | READ |
| `.opencode/` | Agent skills/plugins/config; `node_modules/` is generated | ACTIVE + GENERATED | READ config; SKIP node_modules |
| `.agent/state/` | Older local task state | LEGACY | ASK |
| `diagnostics/` | Outer local logs/runs | GENERATED | SKIP |
| `git_history.txt` | Local history note | unknown | ASK |
| `LICENSE` | MIT license | ACTIVE | READ if needed |

## `BetaChess-main/` source

| Path | Purpose | Status | Agents |
|---|---|---|---|
| `beta_chess/` | Training loop, model, loss, data loaders, metrics, shards | ACTIVE | READ |
| `evaluation/` | Holdout metrics, arena/SPRT, promotion | ACTIVE | READ |
| `search/` | Python MCTS wrapper | ACTIVE | READ |
| `data_generation/` | Data generation package | ACTIVE | READ |
| `native_core/` | Rust/PyO3 engine; `src/` source, `target/` build output | ACTIVE + GENERATED | READ src; SKIP target |
| `tools/` | Maintained CLIs and diagnostics tools | ACTIVE | READ |
| `tests/` | Pytest suite (`testpaths=["tests"]`) | ACTIVE | READ |
| `docs/` | State, decisions, run briefs, retention docs | ACTIVE | READ |
| `protocols/` | Experiment/design protocols and result tables | ACTIVE | READ |
| `_project_support/` | Older support docs; large AGENTS not loaded | LEGACY | SKIP/ASK |
| `betachess.egg-info/` | Packaging metadata | GENERATED | SKIP |
| `datasets/` | Protected input data; manifests/reports are evidence | DATA | SKIP bulk; ASK manifests |
| `model_data/` | Checkpoints and anchors; production iter236 tracked | DATA | SKIP; ASK before use |
| `runs/` | Historical run directories `iter_*` | GENERATED | SKIP |
| `diagnostics/` | Reports/runs; `human_diag/` has live analysis source | GENERATED + ACTIVE | SKIP output; READ human_diag source |
| `REPORTS/` | Older experiment reports | LEGACY | ASK |
| `test_results/`, `logs/` | Test/run artifacts | GENERATED | SKIP |

## Root files in `BetaChess-main/`

| Path | Purpose | Status | Agents |
|---|---|---|---|
| `pipeline.py`, `encoding.py`, `resources.py` | Main pipeline, action encoding, resource policy | ACTIVE | READ |
| `config.py`, `settings.json`, `training_checkpoint.json` | Production config/pointer | PROTECTED | DO NOT TOUCH |
| `play.py`, `benchmark.py`, `activation_analysis.py` | CLI shims | ACTIVE | READ |
| `build_shards_p1.py`, `run_iter1.py`, `run_iter_chunks.py`, `smoke_shard.py`, `lr_check_shard.py`, `test_shards.py`, `verify_shards_p1.py` | Ad-hoc root scripts, decision D11 pending | unknown | ASK; do not move |
| `pyproject.toml`, `requirements.txt`, `README.md` | Build/test config and overview | ACTIVE | READ |
| `training_checkpoint.json.stage2_backup` | Backup pointer | LEGACY | ASK |

## P1 provenance / KEEP (unreferenced by import scan)

AST scan found no importers. Keep; do not delete or move.

| Path | Purpose | Status | Agents |
|---|---|---|---|
| `tools/human_preflight/monthly/parse_month.py` | Parse monthly Lichess PGN to `games_meta.jsonl` (P1 selection input) | P1 provenance / KEEP | READ |
| `tools/human_preflight/monthly/p1_select.py` | Select and split monthly P1 games (option B) | P1 provenance / KEEP | READ |
| `tools/human_preflight/monthly/analyze_month.py` | Audit selected monthly P1 games | P1 provenance / KEEP | READ |
| `evaluation/noninferiority.py` | Decisive-pair non-inferiority SPRT engine (Phase-3 contract) | P1 provenance / KEEP | READ |
| `REPORTS/tt_clock_fix/wsl_diag/gpu_microbench.py` | WSL GPU forward/D2H microbenchmark | KEEP: unknown purpose | ASK |
| `REPORTS/tt_clock_fix/wsl_diag/net_shape_diag.py` | WSL network-shape/search diagnostic | KEEP: unknown purpose | ASK |

## Where do I look for X

| Need | Path |
|---|---|
| Training loop | `BetaChess-main/beta_chess/trainer.py` |
| Loss / legal-masked CE | `BetaChess-main/beta_chess/loss.py` |
| Model / policy-value heads | `BetaChess-main/beta_chess/model.py` |
| Data loader | `BetaChess-main/beta_chess/data_loader.py` |
| Human shard builder | `BetaChess-main/beta_chess/human_shards.py`, `BetaChess-main/tools/human_shard_builder.py` |
| Human run driver | `BetaChess-main/tools/human_run_driver.py` |
| Metrics / evaluation | `BetaChess-main/evaluation/metrics.py`, `BetaChess-main/beta_chess/metrics.py` |
| Arena / SPRT | `BetaChess-main/evaluation/arena.py` |
| Action encoding (Python/Rust) | `BetaChess-main/encoding.py`, `BetaChess-main/native_core/src/encode.rs` |
| Search (Rust/Python) | `BetaChess-main/native_core/src/search.rs`, `BetaChess-main/search/mcts.py` |
| Tests | `BetaChess-main/tests/` |
| Numerical decisions register | `BetaChess-main/docs/NUMERICAL_DECISIONS.md` |
| Resumable state | `BetaChess-main/docs/AGENT_STATE.md` |

## Protected / concurrent

`BetaChess-main/tools/diagnostics_orchestrator.py`, its tests,
`docs/diagnostics_orchestrator_gaps.md`, `config.py`, and `tools/README.md` are
concurrent work. Read-only; do not edit or stage.
