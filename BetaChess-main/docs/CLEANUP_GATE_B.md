# Gate B cleanup (narrowed, non-checkpoint) — completed
Date: 2026-10-17
## Removed (non-checkpoint)
- Raw logs: BetaChess-main/logs
- Eval PGNs: BetaChess-main/eval_pgns
- Build cache: BetaChess-main/native_core/target
- Tool caches: BetaChess-main/.mypy_cache, .pytest_cache, .ruff_cache; outer .mypy_cache, .pytest_cache, .ruff_cache
- Epoch PNGs: diagnostics/archive/loss_curves/*.png (229)
- Redundant: BetaChess-main/search_quality_suite.json
Total removed: ~10,310 files, ~661 MB
## Preserved
- metrics.csv, manifests, config untouched
- diagnostics/curated/ (9 files) intact
- Checkpoints: iter235 (b20d78c1...) and iter236 (ed1a4c6..., equals arena hash) — PROTECTED (both)
- trained8 fixtures in active model_data/ (available for tests)
- training_checkpoint.json: last_completed_iteration=235 (pointer; not relabeled)
## Checkpoint identity
- last_completed_iteration=235 -> current_net_b8c128_iter235.pth.tar (sha256 b20d78c14799)
- current_net_b8c128_iter236.pth.tar (sha256 ed1a4c6447b7) equals arena hash; discrepancy noted
- Both protected pending approval
## Post-cleanup
- Inner: 1440 files, ~0.66 GB (from ~1.09 GB)
- Git status includes unrelated prior tracked changes; cleanup added docs/CLEANUP_GATE_B.md
- Focused tests (test_models): 10 passed, 1 expected failure (nested ExistingTestSuite external dir missing)
Gates C,D not executed.
